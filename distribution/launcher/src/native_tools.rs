//! Native CLI tool bank client, per-model renderer, native tool-call parser,
//! configurable combined 16k native-budget guard, and hybrid `runtime_read`
//! execution loop for all `aimee-native` engines (Radiance, vLLM, llama.cpp,
//! SGLang, MLX, Strata, Basalt) and models (Qwen4, Qwen3.8, Gemma4).
//!
//! Zero MCP dependency: consumes Aimee's CLI-backed `POST /v1/native/tools`
//! export and executes `runtime_read` commands via enrolled
//! `POST /v1/commands/<group>.<verb>` with `{"for_model": true}`.

use crate::Config;
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;

/// Default combined token ceiling across ALL `aimee-native` slots
/// (Slot 0 Persona/Role + Slot 1 Native CLI Tool Bank + Slot 2 Memory/Prefetch).
/// Separate from the LLM's own conversation context window; configurable per
/// deployment.
pub const DEFAULT_NATIVE_BUDGET_TOKENS: u32 = 16_384;
pub const DEFAULT_MAX_HOPS: u32 = 3;
pub const DEFAULT_MAX_RESULT_TOKENS: u32 = 1024;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct NativeToolCommand {
    pub cmd: String,
    pub group: String,
    #[serde(default)]
    pub verb: String,
    pub method: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<String>,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub tier: String,
    /// Server-declared execution class: `"runtime_read"` or `"passthrough"`.
    pub execution: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct NativeToolExemplar {
    pub intent: String,
    pub cmd: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub then: Option<String>,
    pub execution: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct LoopPolicy {
    #[serde(default = "default_native_budget")]
    pub native_bank_budget_tokens: u32,
    #[serde(default = "default_max_hops")]
    pub max_hops: u32,
    #[serde(default = "default_max_result_tokens")]
    pub max_result_tokens: u32,
    #[serde(default = "default_true")]
    pub dedup_identical_calls: bool,
    #[serde(default = "default_true")]
    pub prune_completed_think: bool,
    #[serde(default)]
    pub stop_tokens: HashMap<String, String>,
}

fn default_native_budget() -> u32 {
    DEFAULT_NATIVE_BUDGET_TOKENS
}
fn default_max_hops() -> u32 {
    DEFAULT_MAX_HOPS
}
fn default_max_result_tokens() -> u32 {
    DEFAULT_MAX_RESULT_TOKENS
}
fn default_true() -> bool {
    true
}

impl Default for LoopPolicy {
    fn default() -> Self {
        let mut stop_tokens = HashMap::new();
        stop_tokens.insert("qwen4".into(), "</tool_call>".into());
        stop_tokens.insert("qwen3_8".into(), "</tool_call>".into());
        stop_tokens.insert("gemma4".into(), "<tool_call|>".into());
        Self {
            native_bank_budget_tokens: DEFAULT_NATIVE_BUDGET_TOKENS,
            max_hops: DEFAULT_MAX_HOPS,
            max_result_tokens: DEFAULT_MAX_RESULT_TOKENS,
            dedup_identical_calls: true,
            prune_completed_think: true,
            stop_tokens,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct NativeToolsBank {
    pub schema: u32,
    pub surface: String,
    #[serde(default)]
    pub profile: String,
    pub generation: u64,
    pub digest: String,
    pub budget_tokens: u32,
    pub token_estimate: u32,
    #[serde(default)]
    pub truncated: bool,
    pub commands: Vec<NativeToolCommand>,
    #[serde(default)]
    pub loop_policy: LoopPolicy,
    #[serde(default)]
    pub exemplars: Vec<NativeToolExemplar>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grammar_ebnf: Option<String>,
}

impl NativeToolsBank {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.schema == 1, "unsupported native tools schema {}", self.schema);
        ensure!(self.surface == "cli", "expected cli native tools surface, got {}", self.surface);
        ensure!(
            self.digest.starts_with("sha256:") && self.digest.len() == 71,
            "invalid native tools digest"
        );
        ensure!(
            self.token_estimate <= self.budget_tokens,
            "native tools token_estimate {} exceeds budget_tokens {}",
            self.token_estimate,
            self.budget_tokens
        );
        for c in &self.commands {
            ensure!(
                matches!(c.execution.as_str(), "runtime_read" | "passthrough"),
                "invalid execution class {} for {}",
                c.execution,
                c.cmd
            );
        }
        Ok(())
    }

    /// Look up a CLI command string (e.g. `"index span"` or `"aimee index span"` or `"git"`).
    pub fn lookup(&self, command: &str) -> Option<&NativeToolCommand> {
        let normalized = command.trim().strip_prefix("aimee ").unwrap_or(command.trim());
        let mut parts = normalized.split_whitespace();
        let group = parts.next()?;
        let verb = parts.next().unwrap_or("");
        // Exact (group, verb) match first, then bare group (e.g. "git", "delegate", "help").
        self.commands
            .iter()
            .find(|c| c.group == group && c.verb == verb)
            .or_else(|| self.commands.iter().find(|c| c.group == group && c.verb.is_empty()))
    }
}

/// Request options for `POST /v1/native/tools`.
#[derive(Clone, Debug)]
pub struct ToolsFetchRequest<'a> {
    pub profile: Option<&'a str>,
    pub native_budget_tokens: u32,
    pub include_passthrough: bool,
    pub include_grammar: bool,
    pub include_exemplars: bool,
}

impl<'a> Default for ToolsFetchRequest<'a> {
    fn default() -> Self {
        Self {
            profile: Some("agent"),
            native_budget_tokens: DEFAULT_NATIVE_BUDGET_TOKENS,
            include_passthrough: true,
            include_grammar: true,
            include_exemplars: true,
        }
    }
}

/// Fetch the authorized Native CLI Tool Bank from the enrolled Aimee server.
pub fn fetch_native_tools(
    http: &Client,
    connection: &Config,
    req: &ToolsFetchRequest<'_>,
) -> Result<NativeToolsBank> {
    if connection.thinclient_home.is_some() {
        let current = crate::thin_client::open(connection)?;
        return fetch_native_tools_with_token(&current.http, &connection.endpoint, &current.token, req);
    }
    let token = fs::read_to_string(&connection.token_file)?;
    fetch_native_tools_with_token(http, &connection.endpoint, &token, req)
}

pub fn fetch_native_tools_with_token(
    http: &Client,
    endpoint: &str,
    token: &str,
    req: &ToolsFetchRequest<'_>,
) -> Result<NativeToolsBank> {
    crate::validate_endpoint(endpoint)?;
    ensure!(!token.trim().is_empty(), "missing enrolled Aimee credential");
    let mut payload = json!({
        "native_budget_tokens": req.native_budget_tokens,
        "include_passthrough": req.include_passthrough,
        "include_grammar": req.include_grammar,
        "include_exemplars": req.include_exemplars,
    });
    if let Some(p) = req.profile {
        payload["profile"] = Value::String(p.to_string());
    }
    let response = http
        .post(format!("{}/v1/native/tools", endpoint.trim_end_matches('/')))
        .bearer_auth(token.trim())
        .header("Content-Type", "application/json")
        .body(serde_json::to_vec(&payload)?)
        .send()?
        .error_for_status()?;
    let mut bytes = Vec::new();
    response.take((1 << 20) + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 1 << 20, "native tools response exceeds limit");
    let bank: NativeToolsBank = serde_json::from_slice(&bytes)?;
    bank.validate()?;
    Ok(bank)
}

/// Conservative 4-bytes/token estimator matching Aimee's server-side accounting.
pub fn estimate_tokens(text: &str) -> u32 {
    ((text.len() + 3) / 4) as u32
}

/// Enforce the configurable combined `aimee-native` ceiling (default 16,384)
/// across all native slots (Slot 0 Persona + Slot 1 CLI Tool Bank + Slot 2 Memory/Prefetch).
/// Returns remaining native headroom or an error (fail closed).
pub fn check_combined_native_budget(
    configured_budget: u32,
    slot0_persona_tokens: u32,
    slot1_tools_tokens: u32,
    slot2_memory_tokens: u32,
) -> Result<u32> {
    let limit = if configured_budget == 0 {
        DEFAULT_NATIVE_BUDGET_TOKENS
    } else {
        configured_budget
    };
    let total = u64::from(slot0_persona_tokens)
        + u64::from(slot1_tools_tokens)
        + u64::from(slot2_memory_tokens);
    ensure!(
        total <= u64::from(limit),
        "combined aimee-native usage ({total} tokens) exceeds configured native budget ({limit} tokens)"
    );
    Ok((u64::from(limit) - total) as u32)
}

/// Compose the ordered 3-slot native prefix (`Slot 0 Persona -> Slot 1 CLI Tool Bank -> Slot 2 Memory`)
/// required for Qwen4 (GDN + QSA) and Qwen3.8 recurrent state reuse, while
/// enforcing the configurable combined native budget.
pub fn compose_three_slot_native_text(
    slot0_persona: Option<&str>,
    slot1_tools: Option<&str>,
    slot2_memory: Option<&str>,
    configured_budget: u32,
) -> Result<String> {
    let s0 = slot0_persona.map(str::trim).filter(|s| !s.is_empty());
    let s1 = slot1_tools.map(str::trim).filter(|s| !s.is_empty());
    let s2 = slot2_memory.map(str::trim).filter(|s| !s.is_empty());

    let t0 = s0.map(estimate_tokens).unwrap_or(0);
    let t1 = s1.map(estimate_tokens).unwrap_or(0);
    let t2 = s2.map(estimate_tokens).unwrap_or(0);
    let _remaining = check_combined_native_budget(configured_budget, t0, t1, t2)?;

    let mut sections = Vec::new();
    if let Some(p) = s0 {
        sections.push(p.to_string());
    }
    if let Some(t) = s1 {
        sections.push(t.to_string());
    }
    if let Some(m) = s2 {
        sections.push(m.to_string());
    }
    Ok(sections.join("\n\n"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelToolDialect {
    QwenXml,
    Gemma4,
    GenericJson,
}

pub fn detect_dialect(model: &str) -> ModelToolDialect {
    let m = model.to_ascii_lowercase();
    if m.contains("gemma4") || m.contains("gemma-4") || m.contains("gemma") {
        ModelToolDialect::Gemma4
    } else if m.contains("qwen") {
        ModelToolDialect::QwenXml
    } else {
        ModelToolDialect::GenericJson
    }
}

/// Render Slot 1 (Native CLI Tool Bank) in the optimal native tool-calling
/// dialect for the selected model family (`qwen4`/`qwen3-8`, `gemma4`, or generic).
pub fn render_tool_bank_for_model(model: &str, bank: &NativeToolsBank) -> String {
    let dialect = detect_dialect(model);
    let mut out = String::new();

    match dialect {
        ModelToolDialect::QwenXml => {
            out.push_str("# Aimee Native CLI Tool\n");
            out.push_str("Use the single native function `aimee_cli` to invoke Aimee commands:\n");
            out.push_str("<tools>\n");
            out.push_str(
                r#"{"type":"function","function":{"name":"aimee_cli","description":"Run an authorized Aimee CLI command from the catalog below.","parameters":{"type":"object","properties":{"command":{"type":"string"},"args":{"type":"array","items":{"type":"string"}}},"required":["command"]}}}"#,
            );
            out.push_str("\n</tools>\n");
            out.push_str("Emit calls as:\n<tool_call>\n<function=aimee_cli>\n<parameter=command>CMD</parameter>\n<parameter=args>[\"ARG\"]</parameter>\n</function>\n</tool_call>\n");
        }
        ModelToolDialect::Gemma4 => {
            out.push_str("# Aimee Native CLI Tool\n");
            out.push_str("Invoke Aimee commands via `aimee_cli`:\n");
            out.push_str(
                "<|tool_call>call:aimee_cli{command:\"CMD\",args:[\"ARG\"]}<tool_call|>\n",
            );
        }
        ModelToolDialect::GenericJson => {
            out.push_str("# Aimee Native CLI Tool (`aimee_cli`)\n");
            out.push_str("Call `aimee_cli` with `{\"command\":\"CMD\",\"args\":[\"ARG\"]}`.\n");
        }
    }

    out.push_str("\nCommands ([R]=read, [P]=session/write):\n");
    for c in &bank.commands {
        let tag = if c.execution == "runtime_read" { "R" } else { "P" };
        let short_cmd = c.cmd.strip_prefix("aimee ").unwrap_or(&c.cmd);
        match c.usage.as_deref().filter(|u| !u.is_empty()) {
            Some(u) => out.push_str(&format!("- {short_cmd} {u} [{tag}] — {}\n", c.summary)),
            None => out.push_str(&format!("- {short_cmd} [{tag}] — {}\n", c.summary)),
        }
    }

    if !bank.exemplars.is_empty() {
        out.push_str("\nExamples:\n");
        for ex in &bank.exemplars {
            let short_cmd = ex.cmd.strip_prefix("aimee ").unwrap_or(&ex.cmd);
            let args_json = serde_json::to_string(&ex.args).unwrap_or_else(|_| "[]".into());
            match dialect {
                ModelToolDialect::QwenXml => out.push_str(&format!(
                    "- {}: <tool_call><function=aimee_cli><parameter=command>{short_cmd}</parameter><parameter=args>{args_json}</parameter></function></tool_call>\n",
                    ex.intent
                )),
                ModelToolDialect::Gemma4 => out.push_str(&format!(
                    "- {}: <|tool_call>call:aimee_cli{{command:\"{short_cmd}\",args:{args_json}}}<tool_call|>\n",
                    ex.intent
                )),
                ModelToolDialect::GenericJson => out.push_str(&format!(
                    "- {}: {{\"command\":\"{short_cmd}\",\"args\":{args_json}}}\n",
                    ex.intent
                )),
            }
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedCliCall {
    pub id: String,
    pub command: String,
    pub args: Vec<String>,
}

fn parse_args_field(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| match x {
                Value::String(s) => Some(s.clone()),
                Value::Number(n) => Some(n.to_string()),
                Value::Bool(b) => Some(b.to_string()),
                _ => None,
            })
            .collect(),
        Some(Value::String(s)) if !s.trim().is_empty() => {
            if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(s) {
                arr.into_iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            } else {
                vec![s.clone()]
            }
        }
        _ => Vec::new(),
    }
}

/// Parse `aimee_cli` tool calls from either:
///  1. OpenAI `choices[0].message.tool_calls[]` (already parsed by Radiance/vLLM), OR
///  2. Raw native special-token blocks in `choices[0].message.content`
///     (Qwen4/Qwen3.8 `<tool_call>...` XML/JSON or Gemma4 `<|tool_call>call:aimee_cli{...}<tool_call|>`).
pub fn extract_cli_calls_from_completion(resp: &Value) -> Vec<ParsedCliCall> {
    let mut calls = Vec::new();
    let msg = match resp
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
    {
        Some(m) => m,
        None => return calls,
    };

    if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
        for (idx, tc) in tcs.iter().enumerate() {
            let func = tc.get("function").unwrap_or(tc);
            if func.get("name").and_then(|v| v.as_str()) != Some("aimee_cli") {
                continue;
            }
            let args_val: Value = match func.get("arguments") {
                Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::Null),
                Some(v) => v.clone(),
                None => Value::Null,
            };
            if let Some(cmd) = args_val.get("command").and_then(|v| v.as_str()) {
                let id = tc
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call_aimee_{idx}"));
                calls.push(ParsedCliCall {
                    id,
                    command: cmd.trim().to_string(),
                    args: parse_args_field(args_val.get("args")),
                });
            }
        }
    }

    if !calls.is_empty() {
        return calls;
    }

    if let Some(content) = msg.get("content").and_then(|v| v.as_str()) {
        calls.extend(parse_raw_native_cli_calls(content));
    }
    calls
}

pub fn parse_raw_native_cli_calls(content: &str) -> Vec<ParsedCliCall> {
    let mut calls = Vec::new();

    // 1. Qwen4 / Qwen3.8 `<tool_call>...</tool_call>` blocks (XML or Hermes JSON).
    let mut rest = content;
    let mut seq = 0usize;
    while let Some(start) = rest.find("<tool_call>") {
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else {
            break;
        };
        let block = after[..end].trim();
        rest = &after[end + "</tool_call>".len()..];

        if block.contains("<function=aimee_cli>") {
            let cmd = extract_xml_param(block, "command");
            let args_raw = extract_xml_param(block, "args");
            if let Some(command) = cmd {
                let args = args_raw
                    .as_deref()
                    .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    .map(|v| parse_args_field(Some(&v)))
                    .or_else(|| args_raw.map(|s| vec![s]))
                    .unwrap_or_default();
                calls.push(ParsedCliCall {
                    id: format!("call_qwen_{seq}"),
                    command: command.trim().to_string(),
                    args,
                });
                seq += 1;
            }
        } else if let Ok(v) = serde_json::from_str::<Value>(block) {
            if v.get("name").and_then(|x| x.as_str()) == Some("aimee_cli") {
                if let Some(arguments) = v.get("arguments") {
                    if let Some(command) = arguments.get("command").and_then(|x| x.as_str()) {
                        calls.push(ParsedCliCall {
                            id: format!("call_hermes_{seq}"),
                            command: command.trim().to_string(),
                            args: parse_args_field(arguments.get("args")),
                        });
                        seq += 1;
                    }
                }
            }
        }
    }

    // 2. Gemma4 `<|tool_call>call:aimee_cli{command:"...",args:[...]}<tool_call|>` blocks.
    let mut grest = content;
    while let Some(start) = grest.find("<|tool_call>call:aimee_cli{") {
        let after = &grest[start + "<|tool_call>call:aimee_cli{".len()..];
        let Some(end) = after.find("}<tool_call|>") else {
            break;
        };
        let inner = after[..end].trim();
        grest = &after[end + "}<tool_call|>".len()..];

        let jsonish = format!(
            "{{{}}}",
            inner
                .replace("command:", "\"command\":")
                .replace("args:", "\"args\":")
        );
        if let Ok(v) = serde_json::from_str::<Value>(&jsonish) {
            if let Some(command) = v.get("command").and_then(|x| x.as_str()) {
                calls.push(ParsedCliCall {
                    id: format!("call_gemma_{seq}"),
                    command: command.trim().to_string(),
                    args: parse_args_field(v.get("args")),
                });
                seq += 1;
            }
        }
    }

    calls
}

fn extract_xml_param(block: &str, key: &str) -> Option<String> {
    let open = format!("<parameter={key}>");
    let start = block.find(&open)?;
    let after = &block[start + open.len()..];
    let end = after.find("</parameter>")?;
    Some(after[..end].trim().to_string())
}

/// Strip completed-hop `<think>...</think>` and Gemma4 `<|channel>thought...<channel|>`
/// blocks before appending `<tool_response>` in a multi-hop hybrid loop.
pub fn strip_completed_think(text: &str) -> String {
    let mut s = text.to_string();
    for (open, close) in [
        ("<think>", "</think>"),
        ("<|channel>thought", "<channel|>"),
    ] {
        while let Some(start) = s.find(open) {
            if let Some(rel_end) = s[start + open.len()..].find(close) {
                let end = start + open.len() + rel_end + close.len();
                s.replace_range(start..end, "");
            } else {
                break;
            }
        }
    }
    s.trim().to_string()
}

/// Hybrid runtime_read loop state enforcing `max_hops` and exact-call deduplication.
#[derive(Default)]
pub struct HybridLoopGuard {
    pub hops_used: u32,
    pub max_hops: u32,
    pub dedup: bool,
    seen: HashSet<(String, Vec<String>)>,
}

impl HybridLoopGuard {
    pub fn from_policy(policy: &LoopPolicy) -> Self {
        Self {
            hops_used: 0,
            max_hops: policy.max_hops.max(1),
            dedup: policy.dedup_identical_calls,
            seen: HashSet::new(),
        }
    }

    pub fn check_and_record(&mut self, call: &ParsedCliCall) -> std::result::Result<(), &'static str> {
        if self.hops_used >= self.max_hops {
            return Err("hop limit reached; synthesize the answer from gathered evidence");
        }
        let key = (call.command.clone(), call.args.clone());
        if self.dedup && self.seen.contains(&key) {
            return Err("identical call already ran this turn; broaden query or answer directly");
        }
        self.seen.insert(key);
        self.hops_used += 1;
        Ok(())
    }
}

/// Execute a server-declared `runtime_read` CLI command against the enrolled
/// Aimee server via `POST /v1/commands/<method>` with `{"for_model": true}`.
/// Aimee re-authorizes every call independently.
pub fn execute_runtime_read(
    http: &Client,
    connection: &Config,
    cmd_spec: &NativeToolCommand,
    args: &[String],
    max_result_tokens: u32,
) -> Result<Value> {
    ensure!(
        cmd_spec.execution == "runtime_read",
        "refusing in-runtime execution of non-read command {}",
        cmd_spec.cmd
    );
    let mut payload = json!({
        "for_model": true,
        "max_result_tokens": max_result_tokens,
        "args": args,
    });
    if let Some(first) = args.first() {
        payload["query"] = Value::String(first.clone());
    }

    let (client, token) = if connection.thinclient_home.is_some() {
        let current = crate::thin_client::open(connection)?;
        (current.http, current.token)
    } else {
        let tok = fs::read_to_string(&connection.token_file)?;
        (http.clone(), tok)
    };

    let url = format!(
        "{}/v1/commands/{}",
        connection.endpoint.trim_end_matches('/'),
        cmd_spec.method
    );
    let resp = client
        .post(&url)
        .bearer_auth(token.trim())
        .header("Content-Type", "application/json")
        .body(serde_json::to_vec(&payload)?)
        .send()
        .with_context(|| format!("failed to invoke {url}"))?;
    let mut bytes = Vec::new();
    resp.take((1 << 20) + 1).read_to_end(&mut bytes)?;
    let parsed: Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({"error": String::from_utf8_lossy(&bytes).to_string()}));
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bank() -> NativeToolsBank {
        NativeToolsBank {
            schema: 1,
            surface: "cli".into(),
            profile: "agent".into(),
            generation: 5,
            digest: format!("sha256:{}", "a".repeat(64)),
            budget_tokens: 768,
            token_estimate: 420,
            truncated: false,
            commands: vec![
                NativeToolCommand {
                    cmd: "aimee index span".into(),
                    group: "index".into(),
                    verb: "span".into(),
                    method: "index.span".into(),
                    usage: Some("<file> [start] [end]".into()),
                    summary: "Read line range".into(),
                    tier: "agent".into(),
                    execution: "runtime_read".into(),
                },
                NativeToolCommand {
                    cmd: "aimee git".into(),
                    group: "git".into(),
                    verb: "".into(),
                    method: "git.cli".into(),
                    usage: Some("<status|diff|commit|...>".into()),
                    summary: "Git ops".into(),
                    tier: "agent".into(),
                    execution: "passthrough".into(),
                },
            ],
            loop_policy: LoopPolicy::default(),
            exemplars: vec![NativeToolExemplar {
                intent: "read code span".into(),
                cmd: "aimee index span".into(),
                args: vec!["src/main.rs".into(), "1".into(), "40".into()],
                then: None,
                execution: "runtime_read".into(),
            }],
            grammar_ebnf: Some("root ::= \"index span\" | \"git\"\n".into()),
        }
    }

    #[test]
    fn budget_check_defaults_to_16k_and_is_configurable() {
        assert_eq!(check_combined_native_budget(0, 4096, 653, 11635).unwrap(), 0);
        assert!(check_combined_native_budget(0, 4096, 653, 11636).is_err());
        assert_eq!(check_combined_native_budget(32768, 4096, 1024, 20000).unwrap(), 7648);
        assert!(check_combined_native_budget(8192, 4096, 1024, 4000).is_err());
    }

    #[test]
    fn renders_and_parses_qwen4_and_gemma4_dialects() {
        let bank = sample_bank();
        let qwen = render_tool_bank_for_model("qwen4-35b-a3b", &bank);
        assert!(qwen.contains("<function=aimee_cli>"));
        assert!(qwen.contains("index span <file> [start] [end] [R]"));

        let gemma = render_tool_bank_for_model("gemma4-12b", &bank);
        assert!(gemma.contains("<|tool_call>call:aimee_cli{"));

        let qwen_out = "<think>lookup</think>\n<tool_call>\n<function=aimee_cli>\n<parameter=command>index span</parameter>\n<parameter=args>[\"src/lib.rs\",\"1\",\"20\"]</parameter>\n</function>\n</tool_call>";
        let parsed = parse_raw_native_cli_calls(qwen_out);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].command, "index span");
        assert_eq!(parsed[0].args, vec!["src/lib.rs", "1", "20"]);
        assert!(!strip_completed_think(qwen_out).contains("<think>"));

        let gemma_out = "<|channel>thought\ncheck<channel|><|tool_call>call:aimee_cli{command:\"git\",args:[\"status\"]}<tool_call|>";
        let gparsed = parse_raw_native_cli_calls(gemma_out);
        assert_eq!(gparsed.len(), 1);
        assert_eq!(gparsed[0].command, "git");
        assert_eq!(gparsed[0].args, vec!["status"]);
        assert!(!strip_completed_think(gemma_out).contains("<|channel>thought"));
    }

    #[test]
    fn lookup_and_hybrid_loop_guard_enforce_dedup_and_hops() {
        let bank = sample_bank();
        assert_eq!(bank.lookup("index span").unwrap().execution, "runtime_read");
        assert_eq!(bank.lookup("git status").unwrap().execution, "passthrough");

        let mut guard = HybridLoopGuard::from_policy(&bank.loop_policy);
        let c1 = ParsedCliCall {
            id: "1".into(),
            command: "index span".into(),
            args: vec!["a.rs".into()],
        };
        assert!(guard.check_and_record(&c1).is_ok());
        assert!(guard.check_and_record(&c1).is_err());
    }
}