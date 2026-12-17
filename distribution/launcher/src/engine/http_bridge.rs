//! Shared OpenAI-compatible HTTP bridge used by all proxy-based
//! [`InferenceEngine`](super::InferenceEngine) implementations
//! (Radiance, `llama.cpp`, SGLang, MLX, Strata, and Basalt).
//!
//! Centralizes HTTP routing, `X-Aimee-Persona`/`X-Aimee-Role` header parsing,
//! Aimee memory authority lookup (degrading gracefully without memory injection
//! when the authority is unreachable), upstream forwarding, and SSE streaming
//! so individual engines only implement their bank-sync hook.

use super::{MemoryContext, MemoryPolicy, extract_task_hint, fetch_effective_memory};
use crate::Config;
use crate::native_tools::{
    HybridLoopGuard, ModelToolDialect, NativeToolsBank, NativeToolsTelemetry, ParsedCliCall,
    ReadResultCache, ToolsFetchRequest, attach_triggered_grammar, check_combined_native_budget,
    completion_to_sse_bytes, detect_dialect, estimate_tokens, execute_runtime_batch,
    extract_cli_calls_from_completion, fetch_native_tools, inject_aimee_cli_tool,
    is_runtime_executable, render_tool_bank_for_model, strip_completed_think,
};
use crate::primitive::Primitive;
use anyhow::{Context, Result};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::Read;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tiny_http::{Header, Method, Response, Server, StatusCode};

/// In-memory cache of the last successfully fetched static Slot 0 (persona/role
/// instructions) and Slot 1 (`NativeToolsBank`) so transient `/v1/native/primitive`
/// or `/v1/native/tools` outages never drop or mutate `native_bank_id` mid-session
/// and bust the upstream engine's KV prefix cache.
type Slot0Key = (Option<String>, Option<String>);

#[derive(Default)]
struct StaticBankFallbackCache {
    slot0: Mutex<HashMap<Slot0Key, String>>,
    tools: Mutex<Option<NativeToolsBank>>,
}

impl StaticBankFallbackCache {
    fn remember_slot0(&self, persona: Option<&str>, role: Option<&str>, instructions: &str) {
        if instructions.trim().is_empty() {
            return;
        }
        if let Ok(mut map) = self.slot0.lock() {
            map.insert(
                (persona.map(str::to_string), role.map(str::to_string)),
                instructions.to_string(),
            );
        }
    }

    fn get_slot0(&self, persona: Option<&str>, role: Option<&str>) -> Option<String> {
        let map = self.slot0.lock().ok()?;
        map.get(&(persona.map(str::to_string), role.map(str::to_string)))
            .cloned()
    }

    fn remember_tools(&self, bank: &NativeToolsBank) {
        if let Ok(mut guard) = self.tools.lock() {
            *guard = Some(bank.clone());
        }
    }

    fn get_tools(&self) -> Option<NativeToolsBank> {
        self.tools.lock().ok().and_then(|g| g.clone())
    }
}

/// Engine-specific hook plugged into the shared OpenAI HTTP bridge.
pub trait BridgeBackend: Send + Sync + 'static {
    /// Human-readable engine name for logs and error messages.
    fn display_name(&self) -> &str;

    /// Base URL of the upstream inference server (e.g. `http://127.0.0.1:8000`).
    fn upstream_url(&self) -> &str;

    /// Optional fallback model ID when the request omits `"model"`.
    fn default_model(&self) -> Option<&str>;

    /// Additional `GET` routes proxied verbatim to the upstream server
    /// (on top of `/v1/models`, `/health`, `/v1/health`).
    fn extra_get_routes(&self) -> &[&str] {
        &[]
    }

    /// Sync/prepare the Aimee native memory bank on the upstream engine and
    /// mutate `body` as required (e.g. set `native_bank_id` or attach prefix).
    fn prepare_and_attach(
        &self,
        http: &Client,
        model: &str,
        primitive: &Primitive,
        body: &mut Value,
    ) -> Result<()>;
}

/// Returns true for short, non-thinking, no-tool utility/classifier calls
/// (such as Claude Code's auto-mode classifier) that must not have persona,
/// memory, or tool banks injected into their prompt.
fn is_short_utility_request(body: &Value) -> bool {
    let max_tokens = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(Value::as_u64);
    let has_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    let no_thinking = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .is_some_and(|s| s.eq_ignore_ascii_case("none"));
    !has_tools && no_thinking && matches!(max_tokens, Some(1..=512))
}

/// Extract `(project, cwd)` from explicit system/user working-directory markers
/// (such as Claude Code's `- Primary working directory: /path/to/<project>` or
/// OpenCode's `Working directory: /path/to/<project>` lines) when no explicit
/// `X-Aimee-Project` / `X-Aimee-Cwd` header was provided.
fn extract_project_hint(body: &Value) -> (Option<String>, Option<String>) {
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return (None, None);
    };
    const PREFIXES: &[&str] = &[
        "primary working directory:",
        "current working directory:",
        "working directory:",
        "project directory:",
        "project root:",
        "active workspace:",
        "workspace:",
    ];
    for msg in messages {
        let texts: Vec<&str> = match msg.get("content") {
            Some(Value::String(s)) => vec![s.as_str()],
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect(),
            _ => Vec::new(),
        };
        for text in texts {
            for line in text.lines() {
                let trimmed = line
                    .trim()
                    .trim_start_matches(['-', '*', '•', '>'])
                    .trim();
                let lower = trimmed.to_ascii_lowercase();
                for prefix in PREFIXES {
                    if lower.starts_with(prefix) {
                        let raw_path = trimmed[prefix.len()..]
                            .trim()
                            .trim_matches(['`', '"', '\''])
                            .trim_end_matches('/');
                        if !raw_path.is_empty() && raw_path.len() <= 512 {
                            let repo_path = raw_path
                                .split("/.aimee/worktrees/")
                                .next()
                                .unwrap_or(raw_path)
                                .trim_end_matches('/');
                            let base = repo_path
                                .rsplit(['/', '\\'])
                                .next()
                                .unwrap_or("")
                                .trim();
                            let proj = (!base.is_empty()
                                && !matches!(base, "tmp" | "home" | "root" | "var" | "opt"))
                            .then(|| base.to_string());
                            return (proj, Some(raw_path.to_string()));
                        }
                    }
                }
            }
        }
    }
    (None, None)
}

pub fn json_error(status: u16, msg: &str) -> Response<std::io::Cursor<Vec<u8>>> {
    let body = serde_json::to_vec(&json!({"error": {"message": msg, "type": "aimee_native_error"}}))
        .unwrap_or_default();
    let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    Response::from_data(body)
        .with_status_code(StatusCode(status))
        .with_header(header)
}

/// Bind `listen` and serve requests through `backend` until stopped.
pub fn serve_bridge<B: BridgeBackend>(
    listen: &str,
    connection: Config,
    policy: MemoryPolicy,
    backend: B,
) -> Result<()> {
    policy.validate()?;
    let server =
        Server::http(listen).map_err(|e| anyhow::anyhow!("failed to bind {listen}: {e}"))?;
    let http = Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .context("failed to build HTTP client")?;
    let conn = Arc::new(connection);
    let policy = Arc::new(policy);
    let backend = Arc::new(backend);
    let read_cache = Arc::new(ReadResultCache::new(Duration::from_secs(15), 128));
    let telemetry = Arc::new(NativeToolsTelemetry::default());
    let static_cache = Arc::new(StaticBankFallbackCache::default());

    eprintln!(
        "Aimee Native ({}): listening on http://{} -> {} (store={})",
        backend.display_name(),
        listen,
        backend.upstream_url(),
        policy.store
    );

    for request in server.incoming_requests() {
        let http = http.clone();
        let conn = conn.clone();
        let policy = policy.clone();
        let backend = backend.clone();
        let read_cache = read_cache.clone();
        let telemetry = telemetry.clone();
        let static_cache = static_cache.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle_bridge_request_with_state(
                request,
                &http,
                &conn,
                &policy,
                backend.as_ref(),
                Some(&read_cache),
                Some(&telemetry),
                Some(&static_cache),
            ) {
                eprintln!("Aimee Native ({}) error: {e:#}", backend.display_name());
            }
        });
    }
    Ok(())
}

/// Handle a single HTTP request against any [`BridgeBackend`].
pub fn handle_bridge_request<B: BridgeBackend>(
    req: tiny_http::Request,
    http: &Client,
    conn: &Config,
    policy: &MemoryPolicy,
    backend: &B,
) -> Result<()> {
    handle_bridge_request_with_state(req, http, conn, policy, backend, None, None, None)
}

#[allow(clippy::too_many_arguments)]
fn handle_bridge_request_with_state<B: BridgeBackend>(
    mut req: tiny_http::Request,
    http: &Client,
    conn: &Config,
    policy: &MemoryPolicy,
    backend: &B,
    read_cache: Option<&ReadResultCache>,
    telemetry: Option<&NativeToolsTelemetry>,
    static_cache: Option<&StaticBankFallbackCache>,
) -> Result<()> {
    let base = backend.upstream_url().trim_end_matches('/');
    let path = req.url().to_string();

    if *req.method() == Method::Get && path == "/v1/native/telemetry" {
        let snap = telemetry
            .map(|t| t.snapshot())
            .unwrap_or_else(|| NativeToolsTelemetry::default().snapshot());
        let bytes = serde_json::to_vec(&snap).unwrap_or_default();
        let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
        req.respond(
            Response::from_data(bytes)
                .with_status_code(StatusCode(200))
                .with_header(header),
        )?;
        return Ok(());
    }

    let is_passthrough_get = matches!(path.as_str(), "/v1/models" | "/health" | "/v1/health")
        || backend.extra_get_routes().iter().any(|r| *r == path);
    if *req.method() == Method::Get && is_passthrough_get {
        let upstream = http.get(format!("{base}{path}")).send()?;
        let status = upstream.status().as_u16();
        let ct = upstream
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_string();
        let bytes = upstream.bytes()?.to_vec();
        let header = Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).unwrap();
        req.respond(
            Response::from_data(bytes)
                .with_status_code(StatusCode(status))
                .with_header(header),
        )?;
        return Ok(());
    }

    if *req.method() == Method::Post && matches!(path.as_str(), "/v1/chat/completions" | "/chat/completions") {
        let mut req_persona: Option<String> = None;
        let mut req_role: Option<String> = None;
        let mut req_project: Option<String> = None;
        let mut req_workspace: Option<String> = None;
        let mut req_cwd: Option<String> = None;
        let mut req_native_tools = policy.native_tools;
        let mut req_native_budget = policy.native_budget_tokens;
        for h in req.headers() {
            if h.field.equiv("X-Aimee-Persona") {
                let v = h.value.as_str().trim();
                if !v.is_empty() {
                    req_persona = Some(v.to_string());
                }
            } else if h.field.equiv("X-Aimee-Role") {
                let v = h.value.as_str().trim();
                if !v.is_empty() {
                    req_role = Some(v.to_string());
                }
            } else if h.field.equiv("X-Aimee-Project") {
                let v = h.value.as_str().trim();
                if !v.is_empty() {
                    req_project = Some(v.to_string());
                }
            } else if h.field.equiv("X-Aimee-Workspace") {
                let v = h.value.as_str().trim();
                if !v.is_empty() {
                    req_workspace = Some(v.to_string());
                }
            } else if h.field.equiv("X-Aimee-Cwd") {
                let v = h.value.as_str().trim();
                if !v.is_empty() {
                    req_cwd = Some(v.to_string());
                }
            } else if h.field.equiv("X-Aimee-Native-Tools") {
                let v = h.value.as_str().trim();
                req_native_tools = matches!(v, "1" | "true" | "yes" | "on");
            } else if h.field.equiv("X-Aimee-Native-Budget")
                && let Ok(n) = h.value.as_str().trim().parse::<u32>()
                    && n >= 512 {
                        req_native_budget = n;
                    }
        }
        let mut raw = Vec::new();
        req.as_reader().take(64 * 1024 * 1024).read_to_end(&mut raw)?;
        let mut body: Value = match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                req.respond(json_error(400, &format!("invalid JSON body: {e}")))?;
                return Ok(());
            }
        };

        let model = body
            .get("model")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| backend.default_model().map(str::to_string))
            .unwrap_or_default();
        if model.is_empty() {
            req.respond(json_error(400, "missing model field"))?;
            return Ok(());
        }

        strip_volatile_system_headers(&mut body);
        let skip_injection = is_short_utility_request(&body);
        let task_hint = extract_task_hint(&body);
        if req_project.is_none() || req_cwd.is_none() {
            let (inferred_project, inferred_cwd) = extract_project_hint(&body);
            if req_project.is_none() {
                req_project = inferred_project;
            }
            if req_cwd.is_none() {
                req_cwd = inferred_cwd;
            }
        }
        let ctx = MemoryContext {
            query: task_hint.as_deref(),
            persona: req_persona.as_deref(),
            role: req_role.as_deref(),
            project: req_project.as_deref(),
            workspace: req_workspace.as_deref(),
            cwd: req_cwd.as_deref(),
        };
        let mut primitive: Option<Primitive> = if skip_injection {
            None
        } else {
            match fetch_effective_memory(http, conn, policy, &ctx, None) {
                Ok(mut p) => {
                    if let Some(sc) = static_cache {
                        if let Some(instr) = p.instructions.as_deref() {
                            sc.remember_slot0(ctx.persona, ctx.role, instr);
                        } else if let Some(cached) = sc.get_slot0(ctx.persona, ctx.role) {
                            p.instructions = Some(cached);
                        }
                    }
                    Some(p)
                }
                Err(e) => {
                    let cached_slot0 =
                        static_cache.and_then(|sc| sc.get_slot0(ctx.persona, ctx.role));
                    eprintln!(
                        "aimee-native: memory authority unavailable; continuing without Slot 2 recall ({e})"
                    );
                    cached_slot0.map(|instr| Primitive {
                        schema: 1,
                        instructions: Some(instr),
                        tool_bank: None,
                        tool_bank_digest: None,
                        prefetch_hints: Vec::new(),
                        prefetch_context: None,
                        records: Vec::new(),
                    })
                }
            }
        };

        let mut active_tools_bank: Option<NativeToolsBank> = None;
        if req_native_tools && !skip_injection {
            let tools_req = ToolsFetchRequest {
                native_budget_tokens: req_native_budget,
                ..ToolsFetchRequest::default()
            };
            let fetched_bank = match fetch_native_tools(http, conn, &tools_req) {
                Ok(bank) => {
                    if let Some(sc) = static_cache {
                        sc.remember_tools(&bank);
                    }
                    Some(bank)
                }
                Err(e) => {
                    eprintln!(
                        "aimee-native: native tools authority unavailable; checking cached static bank ({e})"
                    );
                    static_cache.and_then(StaticBankFallbackCache::get_tools)
                }
            };
            if let Some(bank) = fetched_bank {
                    // Resolve up to 2 speculative prefetch hints into Slot 2 (bounded + cached),
                    // only when we have project/workspace/cwd context so index.* doesn't 502.
                    if (ctx.project.is_some() || ctx.workspace.is_some() || ctx.cwd.is_some())
                        && let Some(ref mut p) = primitive
                        && !p.prefetch_hints.is_empty()
                    {
                        let mut pf_calls: Vec<ParsedCliCall> = Vec::new();
                        for (i, h) in p.prefetch_hints.iter().take(2).enumerate() {
                            let cmd = if h.kind == "path" {
                                "index structure"
                            } else {
                                "index find"
                            };
                            pf_calls.push(ParsedCliCall {
                                id: format!("prefetch_{i}"),
                                command: cmd.into(),
                                args: vec![h.value.clone()],
                            });
                        }
                        let mut pf_batch = Vec::new();
                        for c in &pf_calls {
                            if let Some(spec) = bank.lookup(&c.command)
                                && spec.execution == "runtime_read" {
                                    pf_batch.push((c, spec));
                                }
                        }
                        if !pf_batch.is_empty() {
                            let pf_res = execute_runtime_batch(
                                http,
                                conn,
                                &pf_batch,
                                512,
                                read_cache,
                                telemetry,
                                ctx.project,
                                ctx.workspace,
                                ctx.cwd,
                            );
                            let mut lines = Vec::new();
                            for ((call, _), val) in pf_batch.iter().zip(pf_res.iter()) {
                                if val.get("error").is_none() {
                                    if let Some(t) = telemetry {
                                        t.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                                    }
                                    lines.push(format!(
                                        "- [prefetch {} {}] {}",
                                        call.command,
                                        call.args.join(" "),
                                        val
                                    ));
                                }
                            }
                            if !lines.is_empty() {
                                p.prefetch_context = Some(lines.join("\n"));
                            }
                        }
                    }

                    let rendered = render_tool_bank_for_model(&model, &bank);
                    let slot0_tok = primitive
                        .as_ref()
                        .and_then(|p| p.instructions.as_deref())
                        .map(estimate_tokens)
                        .unwrap_or(0);
                    let slot1_tok = estimate_tokens(&rendered);
                    let slot2_tok: u32 = primitive
                        .as_ref()
                        .map(|p| {
                            p.records
                                .iter()
                                .map(|r| estimate_tokens(&r.content))
                                .sum::<u32>()
                                + p.prefetch_context
                                    .as_deref()
                                    .map(estimate_tokens)
                                    .unwrap_or(0)
                        })
                        .unwrap_or(0);
                    if let Err(e) = check_combined_native_budget(
                        req_native_budget,
                        slot0_tok,
                        slot1_tok,
                        slot2_tok,
                    ) {
                        req.respond(json_error(400, &format!("{e}")))?;
                        return Ok(());
                    }
                    if let Some(ref mut p) = primitive {
                        p.tool_bank = Some(rendered);
                        p.tool_bank_digest = Some(bank.digest.clone());
                    } else {
                        primitive = Some(Primitive {
                            schema: 1,
                            instructions: None,
                            tool_bank: Some(rendered),
                            tool_bank_digest: Some(bank.digest.clone()),
                            prefetch_hints: Vec::new(),
                            prefetch_context: None,
                            records: Vec::new(),
                        });
                    }
                    attach_triggered_grammar(&model, &bank, &mut body);
                    inject_aimee_cli_tool(&mut body, &bank);
                    active_tools_bank = Some(bank);
            }
        }

        if let Some(ref primitive) = primitive
            && let Err(e) = backend.prepare_and_attach(http, &model, primitive, &mut body)
        {
            req.respond(json_error(
                502,
                &format!("{} native-bank prepare failed: {e}", backend.display_name()),
            ))?;
            return Ok(());
        }
        if std::env::var_os("AIMEE_NATIVE_DEBUG_PREFIX").is_some() {
            log_prefix_fingerprint(&body);
        }

        let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        if let Some(ref bank) = active_tools_bank {
            return run_hybrid_cli_loop(
                req,
                http,
                conn,
                &format!("{base}{path}"),
                &model,
                bank,
                body,
                is_stream,
                read_cache,
                telemetry,
                ctx.project,
                ctx.workspace,
                ctx.cwd,
            );
        }

        let upstream = http
            .post(format!("{base}{path}"))
            .header("Content-Type", "application/json")
            .body(serde_json::to_vec(&body)?)
            .send()?;
        let status = upstream.status().as_u16();
        let ct = upstream
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_string();
        let header = Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).unwrap();
        let response = Response::new(StatusCode(status), vec![header], upstream, None, None);
        req.respond(response)?;
        return Ok(());
    }

    let method = req.method().clone();
    req.respond(json_error(
        404,
        &format!("unsupported route: {} {}", method, path),
    ))?;
    Ok(())
}

fn respond_completion_or_sse(
    req: tiny_http::Request,
    status: u16,
    raw_bytes: Vec<u8>,
    parsed: Option<&Value>,
    as_sse: bool,
) -> Result<()> {
    if as_sse && status == 200
        && let Some(v) = parsed {
            let sse = completion_to_sse_bytes(v);
            let header =
                Header::from_bytes(&b"Content-Type"[..], &b"text/event-stream"[..]).unwrap();
            req.respond(
                Response::from_data(sse)
                    .with_status_code(StatusCode(200))
                    .with_header(header),
            )?;
            return Ok(());
        }
    let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    req.respond(
        Response::from_data(raw_bytes)
            .with_status_code(StatusCode(status))
            .with_header(header),
    )?;
    Ok(())
}

/// Bounded hybrid CLI loop (supports both `stream: false` and `stream: true`):
/// executes server-declared `runtime_read` calls concurrently (fan-out, batch = 1 hop)
/// via enrolled `POST /v1/commands/<method>` (`for_model: true`) with short-TTL caching,
/// prunes completed `<think>` blocks, enforces dedup + `max_hops`, and returns immediately
/// on any `passthrough` call (e.g. `git`, `memory store`, `delegate`).
#[allow(clippy::too_many_arguments)]
fn run_hybrid_cli_loop(
    req: tiny_http::Request,
    http: &Client,
    conn: &Config,
    upstream_url: &str,
    model: &str,
    bank: &NativeToolsBank,
    mut body: Value,
    as_sse: bool,
    read_cache: Option<&ReadResultCache>,
    telemetry: Option<&NativeToolsTelemetry>,
    project: Option<&str>,
    workspace: Option<&str>,
    cwd: Option<&str>,
) -> Result<()> {
    if let Some(t) = telemetry {
        t.turns_total.fetch_add(1, Ordering::Relaxed);
    }
    if as_sse
        && let Some(obj) = body.as_object_mut() {
            obj.insert("stream".into(), Value::Bool(false));
        }
    let mut guard = HybridLoopGuard::from_policy(&bank.loop_policy);
    let dialect = detect_dialect(model);

    loop {
        let upstream = http
            .post(upstream_url)
            .header("Content-Type", "application/json")
            .body(serde_json::to_vec(&body)?)
            .send()?;
        let status = upstream.status().as_u16();
        let bytes = upstream.bytes()?.to_vec();

        if status != 200 {
            return respond_completion_or_sse(req, status, bytes, None, as_sse);
        }

        let resp_json: Value = match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(_) => return respond_completion_or_sse(req, status, bytes, None, as_sse),
        };

        let raw_tool_calls = resp_json
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("tool_calls"))
            .and_then(|t| t.as_array())
            .filter(|a| !a.is_empty())
            .cloned();

        let calls = extract_cli_calls_from_completion(&resp_json);
        if calls.is_empty() {
            return respond_completion_or_sse(req, status, bytes, Some(&resp_json), as_sse);
        }

        // Never swallow a mixed structured batch that also includes a client tool (e.g. Bash/Read).
        if let Some(ref raw_tcs) = raw_tool_calls
            && raw_tcs.len() != calls.len()
        {
            if let Some(t) = telemetry {
                t.passthrough_returns.fetch_add(1, Ordering::Relaxed);
            }
            return respond_completion_or_sse(req, status, bytes, Some(&resp_json), as_sse);
        }

        // If any call is unknown or client-passthrough (e.g. git, delegate),
        // return immediately to Aimee / the caller without executing in-runtime.
        let mut specs = Vec::with_capacity(calls.len());
        let mut all_runtime_exec = true;
        for call in &calls {
            match bank.lookup(&call.command) {
                Some(spec) if is_runtime_executable(spec) => specs.push(spec),
                _ => {
                    all_runtime_exec = false;
                    break;
                }
            }
        }
        if !all_runtime_exec {
            if let Some(t) = telemetry {
                t.passthrough_returns.fetch_add(1, Ordering::Relaxed);
            }
            return respond_completion_or_sse(req, status, bytes, Some(&resp_json), as_sse);
        }

        let assistant_raw = resp_json
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let assistant_clean = if bank.loop_policy.prune_completed_think {
            strip_completed_think(assistant_raw)
        } else {
            assistant_raw.to_string()
        };

        let mut observations = Vec::with_capacity(calls.len());
        let mut raw_obs_strings: Vec<String> = Vec::with_capacity(calls.len());
        match guard.begin_hop() {
            Err(redirect) => {
                let obs_str = serde_json::to_string(&json!({"redirect": redirect}))
                    .unwrap_or_else(|_| "{}".into());
                for _ in &calls {
                    raw_obs_strings.push(obs_str.clone());
                }
                let wrapped = match dialect {
                    ModelToolDialect::Gemma4 => format!("<|tool_response>{obs_str}<tool_response|>"),
                    _ => format!("<tool_response>\n{obs_str}\n</tool_response>"),
                };
                observations.push(wrapped);
            }
            Ok(()) => {
                if let Some(t) = telemetry {
                    t.runtime_read_hops.fetch_add(1, Ordering::Relaxed);
                }
                let mut exec_indices = Vec::new();
                let mut exec_batch = Vec::new();
                let mut slot_obs: Vec<Option<Value>> = vec![None; calls.len()];

                for (idx, (call, spec)) in calls.iter().zip(specs.iter()).enumerate() {
                    match guard.check_dedup(call) {
                        Ok(()) => {
                            exec_indices.push(idx);
                            exec_batch.push((call, *spec));
                        }
                        Err(redirect) => {
                            if let Some(t) = telemetry {
                                t.dedup_intercepts.fetch_add(1, Ordering::Relaxed);
                            }
                            slot_obs[idx] = Some(json!({"redirect": redirect}));
                        }
                    }
                }

                if !exec_batch.is_empty() {
                    let batch_results = execute_runtime_batch(
                        http,
                        conn,
                        &exec_batch,
                        bank.loop_policy.max_result_tokens,
                        read_cache,
                        telemetry,
                        project,
                        workspace,
                        cwd,
                    );
                    for (idx, val) in exec_indices.into_iter().zip(batch_results) {
                        slot_obs[idx] = Some(val);
                    }
                }

                for obs in slot_obs.into_iter().flatten() {
                    let obs_str = serde_json::to_string(&obs).unwrap_or_else(|_| "{}".into());
                    raw_obs_strings.push(obs_str.clone());
                    let wrapped = match dialect {
                        ModelToolDialect::Gemma4 => {
                            format!("<|tool_response>{obs_str}<tool_response|>")
                        }
                        _ => format!("<tool_response>\n{obs_str}\n</tool_response>"),
                    };
                    observations.push(wrapped);
                }
            }
        }

        if let Some(messages) = body.get_mut("messages").and_then(|m| m.as_array_mut()) {
            if let Some(raw_tcs) = raw_tool_calls {
                let mut asst = json!({
                    "role": "assistant",
                    "tool_calls": raw_tcs,
                });
                if !assistant_clean.trim().is_empty() {
                    asst["content"] = Value::String(assistant_clean);
                }
                messages.push(asst);
                for (call, obs_str) in calls.iter().zip(raw_obs_strings.iter()) {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": obs_str,
                    }));
                }
            } else {
                messages.push(json!({"role": "assistant", "content": assistant_clean}));
                messages.push(json!({"role": "user", "content": observations.join("\n")}));
            }
        } else {
            return respond_completion_or_sse(req, status, bytes, Some(&resp_json), as_sse);
        }
    }
}

/// Strip volatile per-request billing headers (such as Claude Code's
/// `x-anthropic-billing-header: ... cch=<per-request-hash>;`) from system
/// messages before forwarding to an OpenAI-compatible engine. Leaving a
/// per-request hash at token 0 of the system prompt busts the upstream KV
/// prefix cache to `cache 0` (or only the static bank size) on every turn.
fn strip_volatile_system_headers(body: &mut Value) {
    let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    let is_billing_line = |line: &str| {
        line.trim_start()
            .to_ascii_lowercase()
            .starts_with("x-anthropic-billing-header:")
    };
    msgs.retain_mut(|msg| {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "system" && role != "developer" {
            return true;
        }
        match msg.get_mut("content") {
            Some(Value::String(s)) => {
                if !s.lines().any(is_billing_line) {
                    return true;
                }
                let kept: Vec<&str> = s.lines().filter(|l| !is_billing_line(l)).collect();
                let cleaned = kept.join("\n");
                let trimmed = cleaned.trim();
                if trimmed.is_empty() {
                    return false;
                }
                *s = trimmed.to_string();
                true
            }
            Some(Value::Array(parts)) => {
                parts.retain_mut(|part| {
                    if part.get("type").and_then(Value::as_str) != Some("text") {
                        return true;
                    }
                    let Some(Value::String(s)) = part.get_mut("text") else {
                        return true;
                    };
                    if !s.lines().any(is_billing_line) {
                        return true;
                    }
                    let kept: Vec<&str> = s.lines().filter(|l| !is_billing_line(l)).collect();
                    let cleaned = kept.join("\n");
                    let trimmed = cleaned.trim();
                    if trimmed.is_empty() {
                        return false;
                    }
                    *s = trimmed.to_string();
                    true
                });
                !parts.is_empty()
            }
            _ => true,
        }
    });
}

fn log_prefix_fingerprint(body: &Value) {
    use sha2::{Digest, Sha256};
    let short_hash = |s: &str| {
        let h = Sha256::digest(s.as_bytes());
        format!("{:02x}{:02x}{:02x}{:02x}", h[0], h[1], h[2], h[3])
    };
    let bank = body
        .get("native_bank_id")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let tools_json = body
        .get("tools")
        .map(Value::to_string)
        .unwrap_or_default();
    let tools_n = body
        .get("tools")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    let mut parts = Vec::new();
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        parts.push(format!("msgs={}", msgs.len()));
        for (i, m) in msgs.iter().take(4).enumerate() {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("?");
            let c = m.get("content").map(Value::to_string).unwrap_or_default();
            let preview: String = c.chars().take(60).collect();
            parts.push(format!(
                "m{i}({role},len={},h={},p={:?})",
                c.len(),
                short_hash(&c),
                preview
            ));
        }
    }
    eprintln!(
        "aimee-native: prefix bank={bank} tools={tools_n}/{} {}",
        short_hash(&tools_json),
        parts.join(" ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct TestBackend {
        upstream: String,
        attached: Arc<std::sync::atomic::AtomicBool>,
    }

    impl BridgeBackend for TestBackend {
        fn display_name(&self) -> &str {
            "TestEngine"
        }
        fn upstream_url(&self) -> &str {
            &self.upstream
        }
        fn default_model(&self) -> Option<&str> {
            None
        }
        fn extra_get_routes(&self) -> &[&str] {
            &["/slots"]
        }
        fn prepare_and_attach(
            &self,
            _http: &Client,
            _model: &str,
            _primitive: &Primitive,
            _body: &mut Value,
        ) -> Result<()> {
            self.attached.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    #[test]
    fn shared_http_bridge_proxies_get_routes_validates_inputs_and_degrades_without_memory() {
        let upstream = Server::http("127.0.0.1:0").unwrap();
        let upstream_url = format!("http://{}", upstream.server_addr().to_ip().unwrap());
        std::thread::spawn(move || {
            for req in upstream.incoming_requests().take(4) {
                let _ = req.respond(Response::from_string(r#"{"ok":true}"#));
            }
        });

        let bridge = Server::http("127.0.0.1:0").unwrap();
        let bridge_url = format!("http://{}", bridge.server_addr().to_ip().unwrap());
        let http_bg = Client::builder().timeout(Duration::from_secs(5)).build().unwrap();
        let conn = Config {
            schema: 1,
            endpoint: "https://127.0.0.1:1".into(),
            token_file: PathBuf::from("/nonexistent-token"),
            memory_root: PathBuf::from("/tmp"),
            ca_file: None,
            client_identity: None,
            connect_address: None,
            thinclient_home: None,
        };
        let policy = MemoryPolicy::new("all", 1024).unwrap();
        let attached = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let backend = TestBackend {
            upstream: upstream_url,
            attached: attached.clone(),
        };

        std::thread::spawn(move || {
            for req in bridge.incoming_requests().take(7) {
                let _ = handle_bridge_request(req, &http_bg, &conn, &policy, &backend);
            }
        });

        let client = Client::new();
        assert_eq!(client.get(format!("{bridge_url}/v1/models")).send().unwrap().status().as_u16(), 200);
        assert_eq!(client.get(format!("{bridge_url}/slots")).send().unwrap().status().as_u16(), 200);
        assert_eq!(client.get(format!("{bridge_url}/unknown")).send().unwrap().status().as_u16(), 404);
        assert_eq!(
            client
                .post(format!("{bridge_url}/v1/chat/completions"))
                .body("{invalid")
                .send()
                .unwrap()
                .status()
                .as_u16(),
            400
        );
        assert_eq!(
            client
                .post(format!("{bridge_url}/v1/chat/completions"))
                .json(&json!({"messages": [{"role": "user", "content": "hi"}]}))
                .send()
                .unwrap()
                .status()
                .as_u16(),
            400
        );
        let resp = client
            .post(format!("{bridge_url}/v1/chat/completions"))
            .header("X-Aimee-Persona", "engineer")
            .header("X-Aimee-Role", "reviewer")
            .json(&json!({"model": "gemma4-12b", "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .unwrap();
        assert_eq!(resp.status().as_u16(), 200);
        assert_eq!(resp.text().unwrap(), r#"{"ok":true}"#);
        assert!(
            !attached.load(Ordering::SeqCst),
            "memory bank must not be attached when memory authority is unavailable"
        );
        // Even with native tools requested, an unreachable Aimee server must not block inference.
        let resp_tools = client
            .post(format!("{bridge_url}/v1/chat/completions"))
            .header("X-Aimee-Native-Tools", "true")
            .json(&json!({"model": "gemma4-12b", "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .unwrap();
        assert_eq!(resp_tools.status().as_u16(), 200);
        assert_eq!(resp_tools.text().unwrap(), r#"{"ok":true}"#);
    }

    #[test]
    fn short_utility_request_detection_matches_classifiers_only() {
        assert!(is_short_utility_request(&json!({
            "model": "qwen4-unbound-iq6r",
            "max_tokens": 64,
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "classify"}]
        })));
        assert!(!is_short_utility_request(&json!({
            "model": "qwen4-unbound-iq6r",
            "max_tokens": 2048,
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "normal"}]
        })));
        assert!(!is_short_utility_request(&json!({
            "model": "qwen4-unbound-iq6r",
            "max_tokens": 64,
            "reasoning_effort": "none",
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "messages": [{"role": "user", "content": "with tools"}]
        })));
        assert!(!is_short_utility_request(&json!({
            "model": "qwen4-unbound-iq6r",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "reasoning unset"}]
        })));
    }

    #[test]
    fn extract_project_hint_reads_working_directory_from_system_message() {
        let (proj, cwd) = extract_project_hint(&json!({
            "messages": [
                {"role": "system", "content": "Environment:\nPrimary working directory: /home/virant/dev/wildside\nPlatform: linux"},
                {"role": "user", "content": "fix bug"}
            ]
        }));
        assert_eq!(proj.as_deref(), Some("wildside"));
        assert_eq!(cwd.as_deref(), Some("/home/virant/dev/wildside"));

        let (wt_proj, wt_cwd) = extract_project_hint(&json!({
            "messages": [
                {"role": "system", "content": "Environment:\n - Primary working directory: `/home/virant/dev/aimee/.aimee/worktrees/abc123/main`\nPlatform: linux"},
                {"role": "user", "content": "fix bug"}
            ]
        }));
        assert_eq!(wt_proj.as_deref(), Some("aimee"));
        assert_eq!(
            wt_cwd.as_deref(),
            Some("/home/virant/dev/aimee/.aimee/worktrees/abc123/main")
        );

        let (none_proj, none_cwd) = extract_project_hint(&json!({
            "messages": [{"role": "user", "content": "hello"}]
        }));
        assert!(none_proj.is_none());
        assert!(none_cwd.is_none());
    }

    #[test]
    fn strip_volatile_system_headers_removes_anthropic_billing_header() {
        let mut body = json!({
            "messages": [
                {"role": "system", "content": "x-anthropic-billing-header: cc_version=2.1.1; cc_entrypoint=cli; cch=abc12;"},
                {"role": "system", "content": "x-anthropic-billing-header: cch=def34;\nYou are an engineer."},
                {"role": "user", "content": "x-anthropic-billing-header: keep user text"}
            ]
        });
        strip_volatile_system_headers(&mut body);
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "You are an engineer.");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[1]["content"], "x-anthropic-billing-header: keep user text");
    }
}
