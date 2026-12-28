//! Native CLI tool bank client, per-model renderer, native tool-call parser,
//! configurable combined 16k native-budget guard, and hybrid `runtime_read`
//! execution loop for all `aimee-native` engines (Radiance, vLLM, llama.cpp,
//! SGLang, MLX, Strata, Basalt) and models (Qwen4, Qwen3.8, Gemma4).
//!
//! Zero MCP dependency: consumes Aimee's CLI-backed `POST /v1/native/tools`
//! export and executes `runtime_read` commands via enrolled
//! `POST /v1/commands/<group>.<verb>` with `{"for_model": true}`.

use crate::Config;
use anyhow::{Result, ensure};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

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
        for spec in DIALECT_SPECS {
            if let Some(stop) = spec.stop_token {
                for key in spec.policy_keys {
                    stop_tokens.insert((*key).into(), stop.into());
                }
            }
        }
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

fn build_tools_fetch_payload(req: &ToolsFetchRequest<'_>) -> Value {
    let mut payload = json!({
        "native_budget_tokens": req.native_budget_tokens,
        "include_passthrough": req.include_passthrough,
        "include_grammar": req.include_grammar,
        "include_exemplars": req.include_exemplars,
    });
    if let Some(p) = req.profile {
        payload["profile"] = Value::String(p.to_string());
    }
    payload
}

/// Fetch the authorized Native CLI Tool Bank from the enrolled Aimee server.
pub fn fetch_native_tools(
    http: &Client,
    connection: &Config,
    req: &ToolsFetchRequest<'_>,
) -> Result<NativeToolsBank> {
    let payload = build_tools_fetch_payload(req);
    let bytes = crate::thin_client::post_json(
        http,
        connection,
        "/v1/native/tools",
        &payload,
        None,
        true,
    )?;
    let bank: NativeToolsBank = serde_json::from_slice(&bytes)?;
    bank.validate()?;
    Ok(bank)
}

pub fn fetch_native_tools_with_token(
    http: &Client,
    endpoint: &str,
    token: &str,
    req: &ToolsFetchRequest<'_>,
) -> Result<NativeToolsBank> {
    let payload = build_tools_fetch_payload(req);
    let bytes = crate::thin_client::post_json_with_token(
        http,
        endpoint,
        token,
        "/v1/native/tools",
        &payload,
        true,
    )?;
    let bank: NativeToolsBank = serde_json::from_slice(&bytes)?;
    bank.validate()?;
    Ok(bank)
}

/// Conservative 4-bytes/token estimator matching Aimee's server-side accounting.
pub fn estimate_tokens(text: &str) -> u32 {
    text.len().div_ceil(4) as u32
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
    MuseAtem,
    MistralTekken,
    Inkling2,
    DeepSeekDsml,
    MiniMaxXml,
    GlmXml,
    GenericJson,
}

/// Wire format describing how a model family renders and emits `aimee_cli` calls.
#[derive(Clone, Copy, Debug)]
pub enum CallWireFormat {
    /// Tagged XML/ATEM/DSML-style invocation with named `command` and `args` parameters.
    TaggedParams {
        id_prefix: &'static str,
        header_title: &'static str,
        syntax_hint: &'static str,
        schema_preamble: Option<&'static str>,
        outer_open: &'static str,
        outer_close: &'static str,
        invoke_open: &'static str,
        invoke_close: &'static str,
        param_prefix: &'static str,
        param_suffix: &'static str,
        param_close: &'static str,
        allow_hermes_json: bool,
        /// When true, emits DeepSeek DSML `string="true"` / `string="false"` parameter
        /// attributes and accepts optional attributes before `>` when parsing.
        typed_string_attr: bool,
    },
    /// Prefixed JSON-object invocation (with optional unquoted `command:`/`args:` keys).
    PrefixedJson {
        id_prefix: &'static str,
        header_title: &'static str,
        syntax_hint: &'static str,
        prefix: &'static str,
        suffix: &'static str,
        unquoted_keys: bool,
        inline_example_backticks: bool,
    },
    /// Prefixed JSON envelope invocation (`{"name":"aimee_cli","args":{"command":...,"args":[...]}}`,
    /// e.g. Inkling 2 Mini `<|content_invoke_tool_json|>...<|end_message|>`).
    PrefixedEnvelopeJson {
        id_prefix: &'static str,
        header_title: &'static str,
        syntax_hint: &'static str,
        render_prefix: &'static str,
        parse_prefix: &'static str,
        suffix: &'static str,
        args_field: &'static str,
    },
    /// MiniMax M3.1 / M4 namespaced XML invocation
    /// (`]<]minimax[>[<tool_call> ... ]<]minimax[>[<invoke name="aimee_cli">]<]minimax[>[<command>...`).
    MiniMaxXml {
        id_prefix: &'static str,
        header_title: &'static str,
        syntax_hint: &'static str,
        ns: &'static str,
        outer_open: &'static str,
        outer_close: &'static str,
        invoke_open: &'static str,
        invoke_close: &'static str,
    },
    /// GLM-5 XML `<tool_call>aimee_cli<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.
    GlmArgKeyValue {
        id_prefix: &'static str,
        header_title: &'static str,
        syntax_hint: &'static str,
        open_invoke: &'static str,
        close_tag: &'static str,
    },
}

/// Declarative per-dialect specification driving detection, stop tokens,
/// Slot 1 rendering, raw call parsing, think stripping, grammar triggers, and
/// tool-response wrapping from one table.
#[derive(Clone, Copy, Debug)]
pub struct DialectSpec {
    pub kind: ModelToolDialect,
    pub policy_keys: &'static [&'static str],
    pub match_tokens: &'static [&'static str],
    pub stop_token: Option<&'static str>,
    pub grammar_trigger: &'static str,
    pub response_wrap: (&'static str, &'static str),
    pub think_tags: &'static [(&'static str, &'static str)],
    pub wire: CallWireFormat,
}

const QWEN_TOOL_SCHEMA_PREAMBLE: &str = concat!(
    "Use the single native function `aimee_cli` to invoke Aimee commands:\n",
    "<tools>\n",
    r#"{"type":"function","function":{"name":"aimee_cli","description":"Run an authorized Aimee CLI command from the catalog below.","parameters":{"type":"object","properties":{"command":{"type":"string"},"args":{"type":"array","items":{"type":"string"}}},"required":["command"]}}}"#,
    "\n</tools>\n",
);

const DEFAULT_RESPONSE_WRAP: (&str, &str) = ("<tool_response>\n", "\n</tool_response>");

/// Ordered dialect specifications (checked in order when falling back from exact
/// catalog lookup to model-name substring matching).
pub const DIALECT_SPECS: &[DialectSpec] = &[
    DialectSpec {
        kind: ModelToolDialect::Gemma4,
        policy_keys: &["gemma4"],
        match_tokens: &["gemma4", "gemma-4", "gemma"],
        stop_token: Some("<tool_call|>"),
        grammar_trigger: "<|tool_call>",
        response_wrap: ("<|tool_response>", "<tool_response|>"),
        think_tags: &[("<|channel>thought", "<channel|>")],
        wire: CallWireFormat::PrefixedJson {
            id_prefix: "call_gemma",
            header_title: "# Aimee Native CLI Tool\n",
            syntax_hint: "Invoke Aimee commands via `aimee_cli`:\n",
            prefix: "<|tool_call>call:aimee_cli",
            suffix: "<tool_call|>",
            unquoted_keys: true,
            inline_example_backticks: false,
        },
    },
    DialectSpec {
        kind: ModelToolDialect::MuseAtem,
        policy_keys: &["muse_glimmer"],
        match_tokens: &["muse", "glimmer", "atem"],
        stop_token: Some("</atem:function_calls>"),
        grammar_trigger: "<atem:function_calls>",
        response_wrap: DEFAULT_RESPONSE_WRAP,
        think_tags: &[
            ("<|start|>assistant to=self<|message|>", "<|eom|>"),
            ("to=self<|message|>", "<|eom|>"),
        ],
        wire: CallWireFormat::TaggedParams {
            id_prefix: "call_atem",
            header_title: "# Aimee Native CLI Tool\n",
            syntax_hint: "Invoke Aimee commands via `aimee_cli` using ATEM:\n",
            schema_preamble: None,
            outer_open: "<atem:function_calls>",
            outer_close: "</atem:function_calls>",
            invoke_open: "<atem:invoke name=\"aimee_cli\">",
            invoke_close: "</atem:invoke>",
            param_prefix: "<atem:parameter name=\"",
            param_suffix: "\">",
            param_close: "</atem:parameter>",
            allow_hermes_json: false,
            typed_string_attr: false,
        },
    },
    DialectSpec {
        kind: ModelToolDialect::MistralTekken,
        policy_keys: &["nemochonk"],
        match_tokens: &["nemochonk", "mistral", "tekken"],
        stop_token: Some("</s>"),
        grammar_trigger: "[TOOL_CALLS]",
        response_wrap: DEFAULT_RESPONSE_WRAP,
        think_tags: &[("[THINK]", "[/THINK]")],
        wire: CallWireFormat::PrefixedJson {
            id_prefix: "call_tekken",
            header_title: "# Aimee Native CLI Tool\n",
            syntax_hint: "Invoke Aimee commands via `aimee_cli`:\n",
            prefix: "[TOOL_CALLS]aimee_cli[ARGS]",
            suffix: "",
            unquoted_keys: false,
            inline_example_backticks: false,
        },
    },
    DialectSpec {
        kind: ModelToolDialect::Inkling2,
        policy_keys: &["inkling2_mini", "inkling2"],
        match_tokens: &["inkling"],
        stop_token: Some("<|end_message|>"),
        grammar_trigger: "<|content_invoke_tool_json|>",
        response_wrap: ("<|message_tool|>aimee_cli<|content_text|>", "<|end_message|>"),
        think_tags: &[
            ("<|message_model|><|content_thinking|>", "<|end_message|>"),
            ("<|content_thinking|>", "<|end_message|>"),
        ],
        wire: CallWireFormat::PrefixedEnvelopeJson {
            id_prefix: "call_inkling",
            header_title: "# Aimee Native CLI Tool\n",
            syntax_hint: "Invoke Aimee commands via `aimee_cli`:\n",
            render_prefix: "<|message_model|>aimee_cli<|content_invoke_tool_json|>",
            parse_prefix: "<|content_invoke_tool_json|>",
            suffix: "<|end_message|>",
            args_field: "args",
        },
    },
    DialectSpec {
        kind: ModelToolDialect::DeepSeekDsml,
        policy_keys: &["deepseek", "deepseek_v3", "deepseek_v3_2", "deepseek_v4"],
        match_tokens: &["deepseek"],
        stop_token: Some("</｜DSML｜function_calls>"),
        grammar_trigger: "<｜DSML｜function_calls>",
        response_wrap: ("<function_results>\n", "\n</function_results>"),
        think_tags: &[("<think>", "</think>")],
        wire: CallWireFormat::TaggedParams {
            id_prefix: "call_dsml",
            header_title: "# Aimee Native CLI Tool\n",
            syntax_hint: "Invoke Aimee commands via `aimee_cli` using DSML:\n",
            schema_preamble: None,
            outer_open: "<｜DSML｜function_calls>",
            outer_close: "</｜DSML｜function_calls>",
            invoke_open: "<｜DSML｜invoke name=\"aimee_cli\">",
            invoke_close: "</｜DSML｜invoke>",
            param_prefix: "<｜DSML｜parameter name=\"",
            param_suffix: "\"",
            param_close: "</｜DSML｜parameter>",
            allow_hermes_json: false,
            typed_string_attr: true,
        },
    },
    DialectSpec {
        kind: ModelToolDialect::MiniMaxXml,
        policy_keys: &["minimax", "minimax_m3_1", "minimax_m4"],
        match_tokens: &["minimax"],
        stop_token: Some("]<]minimax[>[</tool_call>"),
        grammar_trigger: "]<]minimax[>[<tool_call>",
        response_wrap: ("<response>", "</response>"),
        think_tags: &[("<mm:think>", "</mm:think>"), ("<think>", "</think>")],
        wire: CallWireFormat::MiniMaxXml {
            id_prefix: "call_minimax",
            header_title: "# Aimee Native CLI Tool\n",
            syntax_hint: "Invoke Aimee commands via `aimee_cli`:\n",
            ns: "]<]minimax[>[",
            outer_open: "]<]minimax[>[<tool_call>",
            outer_close: "]<]minimax[>[</tool_call>",
            invoke_open: "]<]minimax[>[<invoke name=\"aimee_cli\">",
            invoke_close: "]<]minimax[>[</invoke>",
        },
    },
    DialectSpec {
        kind: ModelToolDialect::GlmXml,
        policy_keys: &["glm5", "glm5_3", "glm5_4"],
        match_tokens: &["glm-5", "glm5", "glm_loop", "glm_5"],
        stop_token: Some("</tool_call>"),
        grammar_trigger: "<tool_call>",
        response_wrap: ("<tool_response>", "</tool_response>"),
        think_tags: &[("<think>", "</think>")],
        wire: CallWireFormat::GlmArgKeyValue {
            id_prefix: "call_glm",
            header_title: "# Aimee Native CLI Tool\n",
            syntax_hint: "Invoke Aimee commands via `aimee_cli`:\n",
            open_invoke: "<tool_call>aimee_cli",
            close_tag: "</tool_call>",
        },
    },
    DialectSpec {
        kind: ModelToolDialect::QwenXml,
        policy_keys: &["qwen4", "qwen3_8"],
        match_tokens: &["qwen"],
        stop_token: Some("</tool_call>"),
        grammar_trigger: "<tool_call>",
        response_wrap: DEFAULT_RESPONSE_WRAP,
        think_tags: &[("<think>", "</think>")],
        wire: CallWireFormat::TaggedParams {
            id_prefix: "call_qwen",
            header_title: "# Aimee Native CLI Tool\n",
            syntax_hint: "Emit calls as:\n",
            schema_preamble: Some(QWEN_TOOL_SCHEMA_PREAMBLE),
            outer_open: "<tool_call>",
            outer_close: "</tool_call>",
            invoke_open: "<function=aimee_cli>",
            invoke_close: "</function>",
            param_prefix: "<parameter=",
            param_suffix: ">",
            param_close: "</parameter>",
            allow_hermes_json: true,
            typed_string_attr: false,
        },
    },
    DialectSpec {
        kind: ModelToolDialect::GenericJson,
        policy_keys: &[],
        match_tokens: &[],
        stop_token: None,
        grammar_trigger: "<tool_call>",
        response_wrap: DEFAULT_RESPONSE_WRAP,
        think_tags: &[],
        wire: CallWireFormat::PrefixedJson {
            id_prefix: "call_json",
            header_title: "# Aimee Native CLI Tool (`aimee_cli`)\n",
            syntax_hint: "Call `aimee_cli` with ",
            prefix: "",
            suffix: "",
            unquoted_keys: false,
            inline_example_backticks: true,
        },
    },
];

impl ModelToolDialect {
    pub fn spec(self) -> &'static DialectSpec {
        DIALECT_SPECS
            .iter()
            .find(|s| s.kind == self)
            .expect("all ModelToolDialect variants exist in DIALECT_SPECS")
    }

    pub fn wrap_tool_response(self, obs_json: &str) -> String {
        let (open, close) = self.spec().response_wrap;
        format!("{open}{obs_json}{close}")
    }
}

impl DialectSpec {
    fn render_call(&self, command: &str, args_json: &str, multiline: bool) -> String {
        match self.wire {
            CallWireFormat::TaggedParams {
                outer_open,
                outer_close,
                invoke_open,
                invoke_close,
                param_prefix,
                param_suffix,
                param_close,
                typed_string_attr,
                ..
            } => {
                let sep = if multiline { "\n" } else { "" };
                if typed_string_attr {
                    format!(
                        "{outer_open}{sep}{invoke_open}{sep}{param_prefix}command{param_suffix} string=\"true\">{command}{param_close}{sep}{param_prefix}args{param_suffix} string=\"false\">{args_json}{param_close}{sep}{invoke_close}{sep}{outer_close}"
                    )
                } else {
                    format!(
                        "{outer_open}{sep}{invoke_open}{sep}{param_prefix}command{param_suffix}{command}{param_close}{sep}{param_prefix}args{param_suffix}{args_json}{param_close}{sep}{invoke_close}{sep}{outer_close}"
                    )
                }
            }
            CallWireFormat::PrefixedJson {
                prefix,
                suffix,
                unquoted_keys,
                ..
            } => {
                if unquoted_keys {
                    format!("{prefix}{{command:\"{command}\",args:{args_json}}}{suffix}")
                } else {
                    format!("{prefix}{{\"command\":\"{command}\",\"args\":{args_json}}}{suffix}")
                }
            }
            CallWireFormat::PrefixedEnvelopeJson {
                render_prefix,
                suffix,
                args_field,
                ..
            } => {
                format!(
                    "{render_prefix}{{\"name\":\"aimee_cli\",\"{args_field}\":{{\"command\":\"{command}\",\"args\":{args_json}}}}}{suffix}"
                )
            }
            CallWireFormat::MiniMaxXml {
                ns,
                outer_open,
                outer_close,
                invoke_open,
                invoke_close,
                ..
            } => {
                let sep = if multiline { "\n" } else { "" };
                let items_xml = serde_json::from_str::<Vec<String>>(args_json)
                    .map(|items| {
                        items
                            .into_iter()
                            .map(|item| format!("{ns}<item>{item}{ns}</item>"))
                            .collect::<String>()
                    })
                    .unwrap_or_else(|_| args_json.to_string());
                format!(
                    "{outer_open}{sep}{invoke_open}{ns}<command>{command}{ns}</command>{ns}<args>{items_xml}{ns}</args>{invoke_close}{sep}{outer_close}"
                )
            }
            CallWireFormat::GlmArgKeyValue {
                open_invoke,
                close_tag,
                ..
            } => {
                format!(
                    "{open_invoke}<arg_key>command</arg_key><arg_value>{command}</arg_value><arg_key>args</arg_key><arg_value>{args_json}</arg_value>{close_tag}"
                )
            }
        }
    }

    fn render_header(&self) -> String {
        let mut out = String::new();
        match self.wire {
            CallWireFormat::TaggedParams {
                header_title,
                syntax_hint,
                schema_preamble,
                ..
            } => {
                out.push_str(header_title);
                if let Some(preamble) = schema_preamble {
                    out.push_str(preamble);
                }
                out.push_str(syntax_hint);
                out.push_str(&self.render_call("CMD", "[\"ARG\"]", true));
                out.push('\n');
            }
            CallWireFormat::PrefixedJson {
                header_title,
                syntax_hint,
                inline_example_backticks,
                ..
            } => {
                out.push_str(header_title);
                out.push_str(syntax_hint);
                let sample = self.render_call("CMD", "[\"ARG\"]", false);
                if inline_example_backticks {
                    out.push_str(&format!("`{sample}`.\n"));
                } else {
                    out.push_str(&sample);
                    out.push('\n');
                }
            }
            CallWireFormat::PrefixedEnvelopeJson {
                header_title,
                syntax_hint,
                ..
            }
            | CallWireFormat::GlmArgKeyValue {
                header_title,
                syntax_hint,
                ..
            } => {
                out.push_str(header_title);
                out.push_str(syntax_hint);
                out.push_str(&self.render_call("CMD", "[\"ARG\"]", false));
                out.push('\n');
            }
            CallWireFormat::MiniMaxXml {
                header_title,
                syntax_hint,
                ..
            } => {
                out.push_str(header_title);
                out.push_str(syntax_hint);
                out.push_str(&self.render_call("CMD", "[\"ARG\"]", true));
                out.push('\n');
            }
        }
        out
    }

    fn parse_calls(&self, content: &str, seq: &mut usize, calls: &mut Vec<ParsedCliCall>) {
        match self.wire {
            CallWireFormat::TaggedParams {
                id_prefix,
                outer_open,
                outer_close,
                invoke_open,
                invoke_close,
                param_prefix,
                param_suffix,
                param_close,
                allow_hermes_json,
                typed_string_attr,
                ..
            } => {
                // Parse tagged invocations (`<function=aimee_cli>...</function>`,
                // `<atem:invoke name="aimee_cli">...</atem:invoke>`, or
                // `<｜DSML｜invoke name="aimee_cli">...</｜DSML｜invoke>`),
                // tolerating a stop-token-stripped outer closing tag.
                let mut rest = content;
                while let Some(start) = rest.find(invoke_open) {
                    let after = &rest[start + invoke_open.len()..];
                    let Some(end) = after.find(invoke_close) else {
                        break;
                    };
                    let block = &after[..end];
                    rest = &after[end + invoke_close.len()..];
                    if let Some(command) = extract_tagged_param(
                        block,
                        param_prefix,
                        param_suffix,
                        param_close,
                        "command",
                        typed_string_attr,
                    ) {
                        let args_raw = extract_tagged_param(
                            block,
                            param_prefix,
                            param_suffix,
                            param_close,
                            "args",
                            typed_string_attr,
                        );
                        let args = args_raw
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<Value>(s).ok())
                            .map(|v| parse_args_field(Some(&v)))
                            .or_else(|| args_raw.map(|s| vec![s]))
                            .unwrap_or_default();
                        calls.push(ParsedCliCall {
                            id: format!("{id_prefix}_{}", *seq),
                            command: command.trim().to_string(),
                            args,
                        });
                        *seq += 1;
                    }
                }

                // Also accept Hermes-style JSON blocks inside `outer_open` when enabled.
                if allow_hermes_json {
                    let mut hrest = content;
                    while let Some(start) = hrest.find(outer_open) {
                        let after = &hrest[start + outer_open.len()..];
                        let (block, next_rest) = if let Some(end) = after.find(outer_close) {
                            (after[..end].trim(), &after[end + outer_close.len()..])
                        } else if after.trim().starts_with('{') && after.trim().ends_with('}') {
                            (after.trim(), "")
                        } else {
                            break;
                        };
                        hrest = next_rest;
                        if block.contains(invoke_open) {
                            continue;
                        }
                        if let Ok(v) = serde_json::from_str::<Value>(block)
                            && v.get("name").and_then(|x| x.as_str()) == Some("aimee_cli")
                            && let Some(arguments) = v.get("arguments")
                            && let Some(command) = arguments.get("command").and_then(|x| x.as_str())
                        {
                            calls.push(ParsedCliCall {
                                id: format!("call_hermes_{}", *seq),
                                command: command.trim().to_string(),
                                args: parse_args_field(arguments.get("args")),
                            });
                            *seq += 1;
                        }
                    }
                }
            }
            CallWireFormat::PrefixedJson {
                id_prefix,
                prefix,
                unquoted_keys,
                ..
            } => {
                if prefix.is_empty() {
                    return;
                }
                let mut rest = content;
                while let Some(start) = rest.find(prefix) {
                    let after = rest[start + prefix.len()..].trim_start();
                    let Some((json_slice, consumed)) = extract_balanced_json_object(after) else {
                        break;
                    };
                    rest = &after[consumed..];
                    let parsed = serde_json::from_str::<Value>(json_slice).or_else(|_| {
                        if unquoted_keys {
                            let quoted = json_slice
                                .replace("command:", "\"command\":")
                                .replace("args:", "\"args\":");
                            serde_json::from_str::<Value>(&quoted)
                        } else {
                            serde_json::from_str::<Value>(json_slice)
                        }
                    });
                    if let Ok(v) = parsed
                        && let Some(command) = v.get("command").and_then(|x| x.as_str())
                    {
                        calls.push(ParsedCliCall {
                            id: format!("{id_prefix}_{}", *seq),
                            command: command.trim().to_string(),
                            args: parse_args_field(v.get("args")),
                        });
                        *seq += 1;
                    }
                }
            }
            CallWireFormat::PrefixedEnvelopeJson {
                id_prefix,
                parse_prefix,
                args_field,
                ..
            } => {
                if parse_prefix.is_empty() {
                    return;
                }
                let mut rest = content;
                while let Some(start) = rest.find(parse_prefix) {
                    let after = rest[start + parse_prefix.len()..].trim_start();
                    let Some((json_slice, consumed)) = extract_balanced_json_object(after) else {
                        break;
                    };
                    rest = &after[consumed..];
                    if let Ok(v) = serde_json::from_str::<Value>(json_slice)
                        && v.get("name").and_then(|x| x.as_str()) == Some("aimee_cli")
                        && let Some(payload) = v.get(args_field).or_else(|| v.get("arguments"))
                        && let Some(command) = payload.get("command").and_then(|x| x.as_str())
                    {
                        calls.push(ParsedCliCall {
                            id: format!("{id_prefix}_{}", *seq),
                            command: command.trim().to_string(),
                            args: parse_args_field(payload.get("args")),
                        });
                        *seq += 1;
                    }
                }
            }
            CallWireFormat::MiniMaxXml {
                id_prefix,
                ns,
                invoke_open,
                invoke_close,
                ..
            } => {
                let mut rest = content;
                while let Some(start) = rest.find(invoke_open) {
                    let after = &rest[start + invoke_open.len()..];
                    let Some(end) = after.find(invoke_close) else {
                        break;
                    };
                    let block = &after[..end];
                    rest = &after[end + invoke_close.len()..];
                    let cmd_open = format!("{ns}<command>");
                    let cmd_close = format!("{ns}</command>");
                    if let Some(command) =
                        extract_tagged_param(block, &cmd_open, "", &cmd_close, "", false)
                    {
                        let args_open = format!("{ns}<args>");
                        let args_close = format!("{ns}</args>");
                        let args_raw =
                            extract_tagged_param(block, &args_open, "", &args_close, "", false);
                        let args = args_raw
                            .as_deref()
                            .map(|raw| parse_minimax_xml_args(raw, ns))
                            .unwrap_or_default();
                        calls.push(ParsedCliCall {
                            id: format!("{id_prefix}_{}", *seq),
                            command: command.trim().to_string(),
                            args,
                        });
                        *seq += 1;
                    }
                }
            }
            CallWireFormat::GlmArgKeyValue {
                id_prefix,
                open_invoke,
                close_tag,
                ..
            } => {
                let mut rest = content;
                while let Some(start) = rest.find(open_invoke) {
                    let after = &rest[start + open_invoke.len()..];
                    let (block, next_rest) = if let Some(end) = after.find(close_tag) {
                        (&after[..end], &after[end + close_tag.len()..])
                    } else if after.contains("<arg_key>") && after.contains("</arg_value>") {
                        (after, "")
                    } else {
                        break;
                    };
                    rest = next_rest;
                    let pairs = extract_glm_arg_pairs(block);
                    if let Some((_, command)) = pairs.iter().find(|(k, _)| k == "command") {
                        let args_raw = pairs.iter().find(|(k, _)| k == "args").map(|(_, v)| v.as_str());
                        let args = args_raw
                            .and_then(|s| serde_json::from_str::<Value>(s).ok())
                            .map(|v| parse_args_field(Some(&v)))
                            .or_else(|| args_raw.filter(|s| !s.is_empty()).map(|s| vec![s.to_string()]))
                            .unwrap_or_default();
                        calls.push(ParsedCliCall {
                            id: format!("{id_prefix}_{}", *seq),
                            command: command.trim().to_string(),
                            args,
                        });
                        *seq += 1;
                    }
                }
            }
        }
    }
}

pub fn detect_dialect(model: &str) -> ModelToolDialect {
    if let Some(entry) = crate::engine::lookup_model_catalog(model) {
        return entry.dialect;
    }
    let m = model.to_ascii_lowercase();
    for spec in DIALECT_SPECS {
        if spec.match_tokens.iter().any(|tok| m.contains(tok)) {
            return spec.kind;
        }
    }
    ModelToolDialect::GenericJson
}

/// Render Slot 1 (Native CLI Tool Bank) in the optimal native tool-calling
/// dialect for the selected model family (`qwen4`/`qwen3-8`, `gemma4`,
/// `muse-glimmer-1.5` ATEM, `nemochonk`/Mistral Tekken v15, or generic).
pub fn render_tool_bank_for_model(model: &str, bank: &NativeToolsBank) -> String {
    let spec = detect_dialect(model).spec();
    let mut out = spec.render_header();

    out.push_str("\nCommands ([R]=in-runtime read, [W]=in-runtime memory write, [P]=client passthrough):\n");
    for c in &bank.commands {
        let tag = if c.execution == "runtime_read" {
            "R"
        } else if c.method == "memory.store" {
            "W"
        } else {
            "P"
        };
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
            let rendered_call = spec.render_call(short_cmd, &args_json, false);
            out.push_str(&format!("- {}: {rendered_call}\n", ex.intent));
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
    let mut seq = 0usize;
    for spec in DIALECT_SPECS {
        spec.parse_calls(content, &mut seq, &mut calls);
    }
    calls
}

fn extract_tagged_param(
    block: &str,
    prefix: &str,
    suffix: &str,
    close: &str,
    key: &str,
    allow_tag_attrs: bool,
) -> Option<String> {
    let open = format!("{prefix}{key}{suffix}");
    let start = block.find(&open)?;
    let mut after = &block[start + open.len()..];
    if allow_tag_attrs {
        let gt = after.find('>')?;
        after = &after[gt + 1..];
    }
    let end = after.find(close)?;
    Some(after[..end].trim().to_string())
}

fn parse_minimax_xml_args(raw: &str, ns: &str) -> Vec<String> {
    let item_open = format!("{ns}<item>");
    let item_close = format!("{ns}</item>");
    if raw.contains(&item_open) {
        let mut out = Vec::new();
        let mut rest = raw;
        while let Some(s) = rest.find(&item_open) {
            let after = &rest[s + item_open.len()..];
            let Some(e) = after.find(&item_close) else {
                break;
            };
            out.push(after[..e].trim().to_string());
            rest = &after[e + item_close.len()..];
        }
        return out;
    }
    serde_json::from_str::<Value>(raw)
        .ok()
        .map(|v| parse_args_field(Some(&v)))
        .or_else(|| (!raw.is_empty()).then(|| vec![raw.to_string()]))
        .unwrap_or_default()
}

fn extract_glm_arg_pairs(block: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut rest = block;
    while let Some(ks) = rest.find("<arg_key>") {
        let after_ks = &rest[ks + "<arg_key>".len()..];
        let Some(ke) = after_ks.find("</arg_key>") else {
            break;
        };
        let key = after_ks[..ke].trim().to_string();
        let after_ke = &after_ks[ke + "</arg_key>".len()..];
        let Some(vs) = after_ke.find("<arg_value>") else {
            break;
        };
        let after_vs = &after_ke[vs + "<arg_value>".len()..];
        let Some(ve) = after_vs.find("</arg_value>") else {
            break;
        };
        let val = after_vs[..ve].trim().to_string();
        pairs.push((key, val));
        rest = &after_vs[ve + "</arg_value>".len()..];
    }
    pairs
}

fn extract_balanced_json_object(s: &str) -> Option<(&str, usize)> {
    if !s.starts_with('{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    for (idx, ch) in s.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let end = idx + ch.len_utf8();
                    return Some((&s[..end], end));
                }
            }
            _ => {}
        }
    }
    None
}

/// Strip completed-hop thinking blocks across all registered dialects before
/// appending `<tool_response>` in a multi-hop hybrid loop.
pub fn strip_completed_think(text: &str) -> String {
    let mut s = text.to_string();
    for (open, close) in DIALECT_SPECS.iter().flat_map(|spec| spec.think_tags.iter().copied()) {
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

    /// Begin one assistant turn batch (counts an entire parallel fan-out as 1 hop).
    pub fn begin_hop(&mut self) -> std::result::Result<(), &'static str> {
        if self.hops_used >= self.max_hops {
            return Err("hop limit reached; synthesize the answer from gathered evidence");
        }
        self.hops_used += 1;
        Ok(())
    }

    /// Check and record exact-call deduplication for one call within the current hop.
    pub fn check_dedup(&mut self, call: &ParsedCliCall) -> std::result::Result<(), &'static str> {
        let key = (call.command.clone(), call.args.clone());
        if self.dedup && self.seen.contains(&key) {
            return Err("identical call already ran this turn; broaden query or answer directly");
        }
        self.seen.insert(key);
        Ok(())
    }

    pub fn check_and_record(&mut self, call: &ParsedCliCall) -> std::result::Result<(), &'static str> {
        self.begin_hop()?;
        self.check_dedup(call)
    }
}

type ReadCacheKey = (String, Vec<String>);
type ReadCacheMap = HashMap<ReadCacheKey, (Instant, Value)>;

/// Short-TTL read cache for `runtime_read` CLI calls and Slot-2 prefetch lookups.
pub struct ReadResultCache {
    ttl: Duration,
    max_entries: usize,
    entries: Mutex<ReadCacheMap>,
}

impl ReadResultCache {
    pub fn new(ttl: Duration, max_entries: usize) -> Self {
        Self {
            ttl,
            max_entries: max_entries.max(8),
            entries: Mutex::new(HashMap::new()),
        }
    }

    pub fn get(&self, method: &str, args: &[String]) -> Option<Value> {
        let mut map = self.entries.lock().ok()?;
        let key = (method.to_string(), args.to_vec());
        if let Some((ts, val)) = map.get(&key) {
            if ts.elapsed() <= self.ttl {
                return Some(val.clone());
            }
            map.remove(&key);
        }
        None
    }

    pub fn put(&self, method: &str, args: &[String], val: Value) {
        if let Ok(mut map) = self.entries.lock() {
            if map.len() >= self.max_entries {
                let ttl = self.ttl;
                map.retain(|_, (ts, _)| ts.elapsed() <= ttl);
                if map.len() >= self.max_entries {
                    map.clear();
                }
            }
            map.insert((method.to_string(), args.to_vec()), (Instant::now(), val));
        }
    }
}

/// Live atomic telemetry for native CLI tool use (exposed at `GET /v1/native/telemetry`).
#[derive(Default)]
pub struct NativeToolsTelemetry {
    pub turns_total: AtomicU64,
    pub runtime_read_hops: AtomicU64,
    pub memory_writes: AtomicU64,
    pub parallel_batches: AtomicU64,
    pub dedup_intercepts: AtomicU64,
    pub passthrough_returns: AtomicU64,
    pub prefetch_hits: AtomicU64,
    pub read_cache_hits: AtomicU64,
    pub total_hop_latency_ms: AtomicU64,
}

impl NativeToolsTelemetry {
    pub fn snapshot(&self) -> Value {
        json!({
            "turns_total": self.turns_total.load(Ordering::Relaxed),
            "runtime_read_hops": self.runtime_read_hops.load(Ordering::Relaxed),
            "memory_writes": self.memory_writes.load(Ordering::Relaxed),
            "parallel_batches": self.parallel_batches.load(Ordering::Relaxed),
            "dedup_intercepts": self.dedup_intercepts.load(Ordering::Relaxed),
            "passthrough_returns": self.passthrough_returns.load(Ordering::Relaxed),
            "prefetch_hits": self.prefetch_hits.load(Ordering::Relaxed),
            "read_cache_hits": self.read_cache_hits.load(Ordering::Relaxed),
            "total_hop_latency_ms": self.total_hop_latency_ms.load(Ordering::Relaxed),
        })
    }
}

/// Returns `true` for commands that `aimee-native` executes in-runtime against
/// the enrolled Aimee server (`runtime_read` commands plus `memory.store`).
pub fn is_runtime_executable(spec: &NativeToolCommand) -> bool {
    spec.execution == "runtime_read" || spec.method == "memory.store"
}

/// Inject a first-class `aimee_cli` function tool into `body["tools"]` when the
/// client provides its own OpenAI `tools` array (e.g., Claude Code / OpenCode)
/// and does not already declare `aimee_cli`.
///
/// Only in-runtime executable (`[R]` + `[W]`) commands from `bank` are advertised
/// so 100% of calls are intercepted and resolved mid-turn inside `aimee-native`
/// without leaking an unknown tool name back to the client harness.
pub fn inject_aimee_cli_tool(body: &mut Value, bank: &NativeToolsBank) {
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return;
    };
    if tools.is_empty() {
        return;
    }
    let already_present = tools.iter().any(|t| {
        t.get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            == Some("aimee_cli")
            || t.get("name").and_then(Value::as_str) == Some("aimee_cli")
    });
    if already_present {
        return;
    }
    let runtime_cmds: Vec<String> = bank
        .commands
        .iter()
        .filter(|c| is_runtime_executable(c))
        .map(|c| c.cmd.strip_prefix("aimee ").unwrap_or(&c.cmd).to_string())
        .collect();
    if runtime_cmds.is_empty() {
        return;
    }
    let desc = format!(
        "Fast in-runtime Aimee CLI for code intelligence and memory (~10ms, no shell overhead). \
         Prefer this INSTEAD of Bash for these commands: {}.",
        runtime_cmds.join(", ")
    );
    tools.push(json!({
        "type": "function",
        "function": {
            "name": "aimee_cli",
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Subcommand without leading `aimee`, e.g. `memory search`, `memory store`, `index find`, `index hybrid`, `index span`.",
                        "enum": runtime_cmds,
                    },
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Positional arguments and optional flags for the command."
                    }
                },
                "required": ["command"]
            }
        }
    }));
}

/// Attach triggered EBNF grammar metadata for Radiance / vLLM samplers
/// (activated lazily only after the model emits its dialect's tool-call trigger).
pub fn attach_triggered_grammar(model: &str, bank: &NativeToolsBank, body: &mut Value) {
    let Some(ref ebnf) = bank.grammar_ebnf else {
        return;
    };
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    if obj.contains_key("response_format") || obj.contains_key("guided_grammar") {
        return;
    }
    let trigger = detect_dialect(model).spec().grammar_trigger;
    obj.insert(
        "aimee_native_grammar".into(),
        json!({
            "trigger": trigger,
            "ebnf": ebnf,
        }),
    );
}

/// Execute a batch of in-runtime calls (`runtime_read` + `memory.store`) concurrently.
/// `runtime_read` calls use the short-TTL cache; `memory.store` writes bypass cache
/// and inherit request `project`/`workspace`/`cwd` when not explicitly supplied.
#[allow(clippy::too_many_arguments)]
pub fn execute_runtime_batch(
    http: &Client,
    connection: &Config,
    batch: &[(&ParsedCliCall, &NativeToolCommand)],
    max_result_tokens: u32,
    cache: Option<&ReadResultCache>,
    telemetry: Option<&NativeToolsTelemetry>,
    project: Option<&str>,
    workspace: Option<&str>,
    cwd: Option<&str>,
) -> Vec<Value> {
    if batch.len() > 1
        && let Some(t) = telemetry {
            t.parallel_batches.fetch_add(1, Ordering::Relaxed);
        }
    let started = Instant::now();
    let results = std::thread::scope(|s| {
        let handles: Vec<_> = batch
            .iter()
            .map(|(call, spec)| {
                s.spawn(move || {
                    if spec.method == "memory.store" {
                        if let Some(t) = telemetry {
                            t.memory_writes.fetch_add(1, Ordering::Relaxed);
                        }
                        return match execute_memory_store(
                            http,
                            connection,
                            &call.args,
                            project,
                            workspace,
                            cwd,
                        ) {
                            Ok(v) => v,
                            Err(e) => json!({"error": format!("{e}")}),
                        };
                    }
                    if let Some(c) = cache
                        && let Some(hit) = c.get(&spec.method, &call.args) {
                            if let Some(t) = telemetry {
                                t.read_cache_hits.fetch_add(1, Ordering::Relaxed);
                            }
                            return hit;
                        }
                    match execute_runtime_read(
                        http,
                        connection,
                        spec,
                        &call.args,
                        max_result_tokens,
                        project,
                        workspace,
                        cwd,
                    ) {
                        Ok(v) => {
                            let is_err = v.get("error").is_some()
                                || v.get("status").and_then(|s| s.as_str()) == Some("error");
                            if !is_err
                                && let Some(c) = cache
                            {
                                c.put(&spec.method, &call.args, v.clone());
                            }
                            v
                        }
                        Err(e) => json!({"error": format!("{e}")}),
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| json!({"error": "worker panicked"})))
            .collect()
    });
    if let Some(t) = telemetry {
        t.total_hop_latency_ms
            .fetch_add(started.elapsed().as_millis() as u64, Ordering::Relaxed);
    }
    results
}

/// Execute a batch of `runtime_read` calls concurrently (fan-out) with short-TTL caching.
pub fn execute_runtime_read_batch(
    http: &Client,
    connection: &Config,
    batch: &[(&ParsedCliCall, &NativeToolCommand)],
    max_result_tokens: u32,
    cache: Option<&ReadResultCache>,
    telemetry: Option<&NativeToolsTelemetry>,
) -> Vec<Value> {
    execute_runtime_batch(
        http,
        connection,
        batch,
        max_result_tokens,
        cache,
        telemetry,
        None,
        None,
        None,
    )
}

/// Convert a non-streaming OpenAI `chat.completion` JSON object into valid
/// OpenAI SSE `chat.completion.chunk` frames + `data: [DONE]`.
pub fn completion_to_sse_bytes(resp: &Value) -> Vec<u8> {
    let id = resp
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("chatcmpl-aimee-native");
    let model = resp.get("model").and_then(|v| v.as_str()).unwrap_or("");
    let created = resp.get("created").and_then(|v| v.as_u64()).unwrap_or(0);
    let choice = resp
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first());
    let msg = choice.and_then(|c| c.get("message"));
    let finish = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .unwrap_or("stop");

    let mut delta = serde_json::Map::new();
    delta.insert("role".into(), json!("assistant"));
    if let Some(content) = msg.and_then(|m| m.get("content")).filter(|v| !v.is_null()) {
        delta.insert("content".into(), content.clone());
    }
    if let Some(tcs) = msg.and_then(|m| m.get("tool_calls")).filter(|v| !v.is_null()) {
        delta.insert("tool_calls".into(), tcs.clone());
    }

    let chunk1 = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": Value::Object(delta),
            "finish_reason": Value::Null,
        }]
    });
    let chunk2 = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": finish,
        }]
    });
    let mut out = String::new();
    out.push_str(&format!("data: {}\n\n", chunk1));
    out.push_str(&format!("data: {}\n\n", chunk2));
    out.push_str("data: [DONE]\n\n");
    out.into_bytes()
}

/// Build a validated `POST /v1/memory/store` JSON payload from CLI-style `args`
/// (`["<key>", "<value...>"]`, with optional `--tier`, `--kind`, `--store`,
/// `--project`, `--workspace`, `--scope`, `--key`, `--content` flags) and
/// request-derived `project`/`workspace`/`cwd` defaults.
pub fn build_memory_store_payload(
    args: &[String],
    default_project: Option<&str>,
    default_workspace: Option<&str>,
    default_cwd: Option<&str>,
) -> Result<Value> {
    let mut key: Option<String> = None;
    let mut content: Option<String> = None;
    let mut tier: Option<String> = None;
    let mut kind: Option<String> = None;
    let mut store: Option<String> = None;
    let mut project: Option<String> = default_project
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let mut workspace: Option<String> = default_workspace
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let mut scope: Option<String> = None;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let take_val = |flag: &str, idx: &mut usize| -> Option<String> {
            if let Some(rest) = arg.strip_prefix(&format!("{flag}=")) {
                return Some(rest.to_string());
            }
            if arg == flag && *idx + 1 < args.len() {
                *idx += 1;
                return Some(args[*idx].clone());
            }
            None
        };
        if let Some(v) = take_val("--key", &mut i) {
            key = Some(v);
        } else if let Some(v) = take_val("--content", &mut i) {
            content = Some(v);
        } else if let Some(v) = take_val("--tier", &mut i) {
            tier = Some(v);
        } else if let Some(v) = take_val("--kind", &mut i) {
            kind = Some(v);
        } else if let Some(v) = take_val("--store", &mut i) {
            store = Some(v);
        } else if let Some(v) = take_val("--project", &mut i) {
            project = Some(v);
        } else if let Some(v) = take_val("--workspace", &mut i) {
            workspace = Some(v);
        } else if let Some(v) = take_val("--scope", &mut i) {
            scope = Some(v);
        } else {
            positionals.push(args[i].clone());
        }
        i += 1;
    }

    let mut pos_iter = positionals.into_iter();
    if key.is_none() {
        key = pos_iter.next();
    }
    if content.is_none() {
        let rest: Vec<String> = pos_iter.collect();
        if !rest.is_empty() {
            content = Some(rest.join(" "));
        }
    }

    let key = key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("memory store requires a non-empty key"))?
        .to_string();
    let content = content
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("memory store requires non-empty content"))?
        .to_string();

    let effective_store = store
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("user");
    let effective_project = project
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut payload = json!({
        "key": key,
        "content": content,
        "tier": tier.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or("L2"),
        "kind": kind.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or("fact"),
        "store": effective_store,
    });
    if let Some(p) = effective_project {
        payload["project"] = Value::String(p.to_string());
    }
    if effective_store != "user"
        && let Some(w) = workspace.as_deref().map(str::trim).filter(|s| !s.is_empty())
    {
        payload["workspace"] = Value::String(w.to_string());
    }
    if let Some(sc) = scope.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        payload["scope"] = Value::String(sc.to_string());
    }
    if let Some(c) = default_cwd.map(str::trim).filter(|s| !s.is_empty()) {
        payload["cwd"] = Value::String(c.to_string());
    }
    Ok(payload)
}

/// Execute `memory store` in-runtime against the enrolled Aimee server via
/// `POST /v1/memory/store`. Aimee re-authorizes every call independently.
pub fn execute_memory_store(
    http: &Client,
    connection: &Config,
    args: &[String],
    project: Option<&str>,
    workspace: Option<&str>,
    cwd: Option<&str>,
) -> Result<Value> {
    let payload = build_memory_store_payload(args, project, workspace, cwd)?;
    let bytes = crate::thin_client::post_json(
        http,
        connection,
        "/v1/memory/store",
        &payload,
        None,
        false,
    )?;
    let parsed: Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({"error": String::from_utf8_lossy(&bytes).to_string()}));
    Ok(parsed)
}

/// Execute a server-declared `runtime_read` CLI command against the enrolled
/// Aimee server via `POST /v1/commands/<method>` with `{"for_model": true}`.
/// Aimee re-authorizes every call independently.
#[allow(clippy::too_many_arguments)]
pub fn execute_runtime_read(
    http: &Client,
    connection: &Config,
    cmd_spec: &NativeToolCommand,
    args: &[String],
    max_result_tokens: u32,
    project: Option<&str>,
    workspace: Option<&str>,
    cwd: Option<&str>,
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
    if let Some(p) = project.map(str::trim).filter(|s| !s.is_empty()) {
        payload["project"] = Value::String(p.to_string());
    }
    if let Some(w) = workspace.map(str::trim).filter(|s| !s.is_empty()) {
        payload["workspace"] = Value::String(w.to_string());
    }
    if let Some(c) = cwd.map(str::trim).filter(|s| !s.is_empty()) {
        payload["cwd"] = Value::String(c.to_string());
    }

    let path = format!("/v1/commands/{}", cmd_spec.method);
    let bytes = crate::thin_client::post_json(http, connection, &path, &payload, None, false)?;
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

    #[test]
    fn batch_hop_ttl_cache_grammar_sse_and_telemetry() {
        let bank = sample_bank();

        // Batch of 2 calls counts as 1 hop, while dedup catches repeat within batch.
        let mut guard = HybridLoopGuard::from_policy(&bank.loop_policy);
        let c1 = ParsedCliCall { id: "1".into(), command: "index span".into(), args: vec!["a.rs".into()] };
        let c2 = ParsedCliCall { id: "2".into(), command: "index span".into(), args: vec!["b.rs".into()] };
        assert!(guard.begin_hop().is_ok());
        assert!(guard.check_dedup(&c1).is_ok());
        assert!(guard.check_dedup(&c2).is_ok());
        assert!(guard.check_dedup(&c1).is_err());
        assert_eq!(guard.hops_used, 1);

        // Short-TTL read cache stores and retrieves hits.
        let cache = ReadResultCache::new(Duration::from_secs(30), 16);
        assert!(cache.get("index.span", &["a.rs".into()]).is_none());
        cache.put("index.span", &["a.rs".into()], json!({"ok": true}));
        assert_eq!(cache.get("index.span", &["a.rs".into()]), Some(json!({"ok": true})));

        // Triggered grammar attaches model-specific trigger and respects explicit response_format.
        let mut qbody = json!({"model": "qwen4-35b-a3b"});
        attach_triggered_grammar("qwen4-35b-a3b", &bank, &mut qbody);
        assert_eq!(qbody["aimee_native_grammar"]["trigger"], "<tool_call>");

        let mut gbody = json!({"model": "gemma4-12b"});
        attach_triggered_grammar("gemma4-12b", &bank, &mut gbody);
        assert_eq!(gbody["aimee_native_grammar"]["trigger"], "<|tool_call>");

        let mut locked = json!({"response_format": {"type": "json_object"}});
        attach_triggered_grammar("qwen4-35b-a3b", &bank, &mut locked);
        assert!(locked.get("aimee_native_grammar").is_none());

        // Completion -> SSE frames produce valid chat.completion.chunk + [DONE].
        let sse = String::from_utf8(completion_to_sse_bytes(&json!({
            "id": "cmpl-1",
            "model": "qwen4-35b-a3b",
            "created": 123,
            "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]
        })))
        .unwrap();
        assert!(sse.contains("\"chat.completion.chunk\""));
        assert!(sse.contains("\"content\":\"done\""));
        assert!(sse.contains("data: [DONE]"));

        // Telemetry snapshot reports atomic counters.
        let tel = NativeToolsTelemetry::default();
        tel.turns_total.fetch_add(2, Ordering::Relaxed);
        tel.parallel_batches.fetch_add(1, Ordering::Relaxed);
        tel.memory_writes.fetch_add(1, Ordering::Relaxed);
        let snap = tel.snapshot();
        assert_eq!(snap["turns_total"], 2);
        assert_eq!(snap["parallel_batches"], 1);
        assert_eq!(snap["memory_writes"], 1);
    }

    #[test]
    fn memory_store_runtime_execution_and_guidance() {
        let mut bank = sample_bank();
        bank.commands.push(NativeToolCommand {
            cmd: "aimee memory store".into(),
            group: "memory".into(),
            verb: "store".into(),
            method: "memory.store".into(),
            usage: Some("<key> <value>".into()),
            summary: "Store a memory".into(),
            tier: "agent".into(),
            execution: "passthrough".into(),
        });

        bank.exemplars.push(NativeToolExemplar {
            intent: "persist a durable project fact or decision".into(),
            cmd: "aimee memory store".into(),
            args: vec![
                "build_target_note".into(),
                "Concise durable fact or decision".into(),
            ],
            then: None,
            execution: "passthrough".into(),
        });

        let store_cmd = bank.lookup("memory store").unwrap();
        assert!(is_runtime_executable(store_cmd));
        let git_cmd = bank.lookup("git").unwrap();
        assert!(!is_runtime_executable(git_cmd));

        let qwen_text = render_tool_bank_for_model("qwen4-unbound-iq6r", &bank);
        assert!(qwen_text.contains("- memory store <key> <value> [W] — Store a memory"));
        assert!(!qwen_text.contains("Memory Persistence:"));
        assert!(qwen_text.contains("<parameter=command>memory store</parameter>"));

        let payload = build_memory_store_payload(
            &[
                "earthbound_tiles".into(),
                "Retail".into(),
                "tiles".into(),
                "are".into(),
                "8x8".into(),
                "--kind".into(),
                "decision".into(),
            ],
            Some("earthbound"),
            Some("dev"),
            Some("/home/virant/dev/earthbound"),
        )
        .unwrap();
        assert_eq!(payload["key"], "earthbound_tiles");
        assert_eq!(payload["content"], "Retail tiles are 8x8");
        assert_eq!(payload["tier"], "L2");
        assert_eq!(payload["kind"], "decision");
        assert_eq!(payload["store"], "user");
        assert_eq!(payload["project"], "earthbound");
        assert!(payload.get("workspace").is_none());
        assert_eq!(payload["cwd"], "/home/virant/dev/earthbound");

        let kb_payload = build_memory_store_payload(
            &[
                "earthbound_tiles".into(),
                "Retail tiles are 8x8".into(),
                "--store".into(),
                "kb".into(),
            ],
            Some("earthbound"),
            Some("dev"),
            Some("/home/virant/dev/earthbound"),
        )
        .unwrap();
        assert_eq!(kb_payload["content"], "Retail tiles are 8x8");
        assert_eq!(kb_payload["store"], "kb");
        assert_eq!(kb_payload["project"], "earthbound");
        assert_eq!(kb_payload["workspace"], "dev");

        // Missing content fails closed.
        assert!(build_memory_store_payload(&["only_key".into()], None, None, None).is_err());

        // Stop-token-stripped Qwen4 (`</tool_call>` removed) and Gemma4 (`<tool_call|>` removed)
        // tool calls still parse cleanly for in-runtime execution.
        let qwen_stopped = "<tool_call>\n<function=aimee_cli>\n<parameter=command>\nmemory search</parameter>\n<parameter=args>[\"earthbound\"]</parameter>\n</function>";
        let qcalls = parse_raw_native_cli_calls(qwen_stopped);
        assert_eq!(qcalls.len(), 1);
        assert_eq!(qcalls[0].command, "memory search");
        assert_eq!(qcalls[0].args, vec!["earthbound"]);

        let gemma_stopped = "<|tool_call>call:aimee_cli{command:\"memory search\",args:[\"saga\"]}";
        let gcalls = parse_raw_native_cli_calls(gemma_stopped);
        assert_eq!(gcalls.len(), 1);
        assert_eq!(gcalls[0].command, "memory search");
        assert_eq!(gcalls[0].args, vec!["saga"]);

        // Injecting `aimee_cli` into a client `tools` array exposes only in-runtime [R]/[W]
        // commands (never passthrough `git`), is idempotent, and skips when no `tools` array exists.
        let mut req_with_tools = json!({
            "model": "qwen4-unbound-iq6r",
            "tools": [{"type": "function", "function": {"name": "Bash", "parameters": {"type": "object"}}}]
        });
        inject_aimee_cli_tool(&mut req_with_tools, &bank);
        inject_aimee_cli_tool(&mut req_with_tools, &bank); // idempotent
        let tools_arr = req_with_tools["tools"].as_array().unwrap();
        assert_eq!(tools_arr.len(), 2);
        assert_eq!(tools_arr[1]["function"]["name"], "aimee_cli");
        let enum_vals: Vec<&str> = tools_arr[1]["function"]["parameters"]["properties"]["command"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(enum_vals.contains(&"memory store"));
        assert!(enum_vals.contains(&"index span"));
        assert!(!enum_vals.contains(&"git"));
    }

    #[test]
    fn renders_and_parses_muse_glimmer_atem_and_nemochonk_tekken_dialects() {
        let bank = sample_bank();

        // Muse Glimmer 1.5 (ATEM) dialect detection, rendering, grammar trigger, and parsing.
        assert_eq!(detect_dialect("Muse-Glimmer-1.5-30B-NVFP4"), ModelToolDialect::MuseAtem);
        assert_eq!(detect_dialect("muse-glimmer-1.5-30b"), ModelToolDialect::MuseAtem);
        let muse = render_tool_bank_for_model("muse-glimmer-1.5-30b", &bank);
        assert!(muse.contains("<atem:function_calls>"));
        assert!(muse.contains("<atem:invoke name=\"aimee_cli\">"));
        assert!(muse.contains("<atem:parameter name=\"command\">index span</atem:parameter>"));

        let mut mbody = json!({"model": "muse-glimmer-1.5-30b"});
        attach_triggered_grammar("muse-glimmer-1.5-30b", &bank, &mut mbody);
        assert_eq!(mbody["aimee_native_grammar"]["trigger"], "<atem:function_calls>");

        let atem_raw = "<|start|>assistant to=self<|message|>plan<|eom|><atem:function_calls>\n<atem:invoke name=\"aimee_cli\">\n<atem:parameter name=\"command\">index span</atem:parameter>\n<atem:parameter name=\"args\">[\"foo.rs\",\"1\",\"20\"]</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let acalls = parse_raw_native_cli_calls(atem_raw);
        assert_eq!(acalls.len(), 1);
        assert_eq!(acalls[0].command, "index span");
        assert_eq!(acalls[0].args, vec!["foo.rs", "1", "20"]);

        // Stop-token-stripped ATEM (`</atem:function_calls>` removed) still parses cleanly.
        let atem_stopped = "<atem:function_calls>\n<atem:invoke name=\"aimee_cli\">\n<atem:parameter name=\"command\">memory search</atem:parameter>\n<atem:parameter name=\"args\">[\"cobalt\"]</atem:parameter>\n</atem:invoke>";
        let ascalls = parse_raw_native_cli_calls(atem_stopped);
        assert_eq!(ascalls.len(), 1);
        assert_eq!(ascalls[0].command, "memory search");
        assert_eq!(ascalls[0].args, vec!["cobalt"]);

        // NemoChonk (Mistral Tekken v15) dialect detection, rendering, grammar trigger, and parsing.
        assert_eq!(detect_dialect("NemoChonk-Nano-95B-A7B-Preview"), ModelToolDialect::MistralTekken);
        assert_eq!(detect_dialect("nemochonk-nano-95b"), ModelToolDialect::MistralTekken);
        let nemo = render_tool_bank_for_model("nemochonk-nano-95b", &bank);
        assert!(nemo.contains("[TOOL_CALLS]aimee_cli[ARGS]"));
        assert!(nemo.contains("\"command\":\"index span\""));

        let mut nbody = json!({"model": "nemochonk-nano-95b"});
        attach_triggered_grammar("nemochonk-nano-95b", &bank, &mut nbody);
        assert_eq!(nbody["aimee_native_grammar"]["trigger"], "[TOOL_CALLS]");

        let tekken_raw = "[THINK]need symbol[/THINK][TOOL_CALLS]aimee_cli[ARGS]{\"command\":\"index span\",\"args\":[\"bar.rs\",\"10\",\"30\"]}</s>";
        let tcalls = parse_raw_native_cli_calls(tekken_raw);
        assert_eq!(tcalls.len(), 1);
        assert_eq!(tcalls[0].command, "index span");
        assert_eq!(tcalls[0].args, vec!["bar.rs", "10", "30"]);

        // Think-block stripping covers NemoChonk, Muse Glimmer, and Inkling 2 Mini.
        assert_eq!(strip_completed_think("[THINK]internal[/THINK]answer"), "answer");
        assert_eq!(
            strip_completed_think("<|start|>assistant to=self<|message|>internal<|eom|>answer"),
            "answer"
        );

        // Inkling 2 Mini dialect detection, rendering, grammar trigger, stop token, parsing, and think stripping.
        assert_eq!(detect_dialect("thinkingmachines/Inkling-2-Mini"), ModelToolDialect::Inkling2);
        assert_eq!(detect_dialect("inkling-2-mini"), ModelToolDialect::Inkling2);
        let ink = render_tool_bank_for_model("inkling-2-mini", &bank);
        assert!(ink.contains("<|message_model|>aimee_cli<|content_invoke_tool_json|>"));
        assert!(ink.contains("\"name\":\"aimee_cli\""));
        assert!(ink.contains("\"command\":\"index span\""));

        let mut ibody = json!({"model": "inkling-2-mini"});
        attach_triggered_grammar("inkling-2-mini", &bank, &mut ibody);
        assert_eq!(ibody["aimee_native_grammar"]["trigger"], "<|content_invoke_tool_json|>");

        let inkling_raw = "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|>aimee_cli<|content_invoke_tool_json|>{\"name\":\"aimee_cli\",\"args\":{\"command\":\"index span\",\"args\":[\"baz.rs\",\"1\",\"20\"]}}<|end_message|>";
        let icalls = parse_raw_native_cli_calls(inkling_raw);
        assert_eq!(icalls.len(), 1);
        assert_eq!(icalls[0].command, "index span");
        assert_eq!(icalls[0].args, vec!["baz.rs", "1", "20"]);
        assert_eq!(
            strip_completed_think("<|message_model|><|content_thinking|>deliberate<|end_message|>answer"),
            "answer"
        );
        assert_eq!(
            ModelToolDialect::Inkling2.wrap_tool_response("{\"ok\":true}"),
            "<|message_tool|>aimee_cli<|content_text|>{\"ok\":true}<|end_message|>"
        );

        // DeepSeek DSML (V3 / V3.2 / V4) dialect detection, rendering, grammar trigger,
        // stop token, tolerant attribute parsing, stop-stripped parsing, and response wrapping.
        for name in [
            "deepseek-ai/DeepSeek-V4-Pro",
            "deepseek-ai/DeepSeek-V4-Flash",
            "deepseek-ai/DeepSeek-V3.2",
            "deepseek-v3",
            "deepseek-v3.2",
            "deepseek-v4-flash",
            "deepseek-v4-pro",
        ] {
            assert_eq!(detect_dialect(name), ModelToolDialect::DeepSeekDsml);
        }
        let ds = render_tool_bank_for_model("deepseek-v4-pro", &bank);
        assert!(ds.contains("<｜DSML｜function_calls>"));
        assert!(ds.contains("<｜DSML｜invoke name=\"aimee_cli\">"));
        assert!(ds.contains("<｜DSML｜parameter name=\"command\" string=\"true\">index span</｜DSML｜parameter>"));
        assert!(ds.contains("<｜DSML｜parameter name=\"args\" string=\"false\">"));

        let mut dbody = json!({"model": "deepseek-v4-pro"});
        attach_triggered_grammar("deepseek-v4-pro", &bank, &mut dbody);
        assert_eq!(dbody["aimee_native_grammar"]["trigger"], "<｜DSML｜function_calls>");

        let dsml_raw = "<think>locate symbol</think><｜DSML｜function_calls>\n<｜DSML｜invoke name=\"aimee_cli\">\n<｜DSML｜parameter name=\"command\" string=\"true\">index span</｜DSML｜parameter>\n<｜DSML｜parameter name=\"args\" string=\"false\">[\"src/main.rs\",\"1\",\"25\"]</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
        let dcalls = parse_raw_native_cli_calls(dsml_raw);
        assert_eq!(dcalls.len(), 1);
        assert_eq!(dcalls[0].command, "index span");
        assert_eq!(dcalls[0].args, vec!["src/main.rs", "1", "25"]);

        // Stop-token-stripped DSML (missing closing </｜DSML｜function_calls> and optional string attr) still parses.
        let dsml_stopped = "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"aimee_cli\">\n<｜DSML｜parameter name=\"command\">memory search</｜DSML｜parameter>\n<｜DSML｜parameter name=\"args\">[\"orion\"]</｜DSML｜parameter>\n</｜DSML｜invoke>";
        let dscalls = parse_raw_native_cli_calls(dsml_stopped);
        assert_eq!(dscalls.len(), 1);
        assert_eq!(dscalls[0].command, "memory search");
        assert_eq!(dscalls[0].args, vec!["orion"]);

        assert_eq!(
            ModelToolDialect::DeepSeekDsml.wrap_tool_response("{\"ok\":true}"),
            "<function_results>\n{\"ok\":true}\n</function_results>"
        );

        // MiniMax M3.1-Flash & M4 dialect detection, rendering, XML <item> + JSON arg parsing,
        // stop-stripped parsing, <mm:think> stripping, and <response> wrapping.
        for name in [
            "MiniMaxAI/MiniMax-M3.1-Flash",
            "MiniMaxAI/MiniMax-M4",
            "minimax-m3.1-flash",
            "minimax-m4",
        ] {
            assert_eq!(detect_dialect(name), ModelToolDialect::MiniMaxXml);
        }
        let mm = render_tool_bank_for_model("minimax-m4", &bank);
        assert!(mm.contains("]<]minimax[>[<tool_call>"));
        assert!(mm.contains("]<]minimax[>[<invoke name=\"aimee_cli\">"));
        assert!(mm.contains("]<]minimax[>[<command>index span]<]minimax[>[</command>"));
        assert!(mm.contains("]<]minimax[>[<item>"));

        let mut mm_body = json!({"model": "minimax-m4"});
        attach_triggered_grammar("minimax-m4", &bank, &mut mm_body);
        assert_eq!(mm_body["aimee_native_grammar"]["trigger"], "]<]minimax[>[<tool_call>");

        let mm_raw = "<mm:think>find def</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"aimee_cli\">]<]minimax[>[<command>index span]<]minimax[>[</command>]<]minimax[>[<args>]<]minimax[>[<item>src/lib.rs]<]minimax[>[</item>]<]minimax[>[<item>1]<]minimax[>[</item>]<]minimax[>[<item>40]<]minimax[>[</item>]<]minimax[>[</args>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";
        let mm_calls = parse_raw_native_cli_calls(mm_raw);
        assert_eq!(mm_calls.len(), 1);
        assert_eq!(mm_calls[0].command, "index span");
        assert_eq!(mm_calls[0].args, vec!["src/lib.rs", "1", "40"]);
        assert_eq!(strip_completed_think("<mm:think>reason</mm:think>answer"), "answer");
        assert_eq!(
            ModelToolDialect::MiniMaxXml.wrap_tool_response("{\"ok\":true}"),
            "<response>{\"ok\":true}</response>"
        );

        // GLM-5.3-Flash & GLM-5.4 dialect detection, rendering, <arg_key>/<arg_value> parsing,
        // stop-stripped parsing, and <tool_response> wrapping (without colliding with QwenXml).
        for name in [
            "zai-org/GLM-5.3-Flash",
            "zai-org/GLM-5.4",
            "glm-5.3-flash",
            "glm-5.4",
        ] {
            assert_eq!(detect_dialect(name), ModelToolDialect::GlmXml);
        }
        let glm = render_tool_bank_for_model("glm-5.4", &bank);
        assert!(glm.contains("<tool_call>aimee_cli<arg_key>command</arg_key><arg_value>index span</arg_value>"));

        let mut glm_body = json!({"model": "glm-5.4"});
        attach_triggered_grammar("glm-5.4", &bank, &mut glm_body);
        assert_eq!(glm_body["aimee_native_grammar"]["trigger"], "<tool_call>");

        let glm_raw = "<think>check code</think><tool_call>aimee_cli<arg_key>command</arg_key><arg_value>index span</arg_value><arg_key>args</arg_key><arg_value>[\"a.rs\",\"10\",\"20\"]</arg_value></tool_call>";
        let glm_calls = parse_raw_native_cli_calls(glm_raw);
        assert_eq!(glm_calls.len(), 1);
        assert_eq!(glm_calls[0].command, "index span");
        assert_eq!(glm_calls[0].args, vec!["a.rs", "10", "20"]);

        let glm_stopped = "<tool_call>aimee_cli<arg_key>command</arg_key><arg_value>memory search</arg_value><arg_key>args</arg_key><arg_value>[\"glm\"]</arg_value>";
        let glm_scalls = parse_raw_native_cli_calls(glm_stopped);
        assert_eq!(glm_scalls.len(), 1);
        assert_eq!(glm_scalls[0].command, "memory search");
        assert_eq!(glm_scalls[0].args, vec!["glm"]);
        assert_eq!(
            ModelToolDialect::GlmXml.wrap_tool_response("{\"ok\":true}"),
            "<tool_response>{\"ok\":true}</tool_response>"
        );
    }

    #[test]
    fn dialect_specs_drive_catalog_stop_tokens_response_wrapping_and_hermes_json() {
        let policy = LoopPolicy::default();
        for spec in DIALECT_SPECS {
            if let Some(stop) = spec.stop_token {
                for key in spec.policy_keys {
                    assert_eq!(policy.stop_tokens.get(*key).map(String::as_str), Some(stop));
                }
            }
        }

        // Every cataloged model resolves deterministically and round-trips through render -> parse.
        let bank = sample_bank();
        for entry in crate::engine::MODEL_CATALOG {
            assert_eq!(detect_dialect(entry.id), entry.dialect);
            assert_eq!(
                crate::engine::model_pins_qsa(entry.id),
                entry.pin_qsa,
                "pin_qsa mismatch for {}",
                entry.id
            );
            let rendered = render_tool_bank_for_model(entry.id, &bank);
            let parsed = parse_raw_native_cli_calls(&rendered);
            assert!(
                parsed.iter().any(|c| c.command == "index span"),
                "failed to round-trip rendered exemplar for {}",
                entry.id
            );
        }

        assert_eq!(
            ModelToolDialect::Gemma4.wrap_tool_response("{\"ok\":true}"),
            "<|tool_response>{\"ok\":true}<tool_response|>"
        );
        assert_eq!(
            ModelToolDialect::QwenXml.wrap_tool_response("{\"ok\":true}"),
            "<tool_response>\n{\"ok\":true}\n</tool_response>"
        );

        // Hermes JSON inside Qwen <tool_call> and already-quoted Gemma4 calls both parse.
        let hermes = r#"<tool_call>{"name":"aimee_cli","arguments":{"command":"index find","args":["foo"]}}</tool_call>"#;
        let hcalls = parse_raw_native_cli_calls(hermes);
        assert_eq!(hcalls.len(), 1);
        assert_eq!(hcalls[0].command, "index find");
        assert_eq!(hcalls[0].args, vec!["foo"]);

        let gemma_quoted = r#"<|tool_call>call:aimee_cli{"command":"index find","args":["bar"]}<tool_call|>"#;
        let gcalls = parse_raw_native_cli_calls(gemma_quoted);
        assert_eq!(gcalls.len(), 1);
        assert_eq!(gcalls[0].command, "index find");
        assert_eq!(gcalls[0].args, vec!["bar"]);
    }
}
