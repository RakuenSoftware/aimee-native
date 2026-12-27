//! Shared OpenAI-compatible HTTP bridge used by all proxy-based
//! [`InferenceEngine`](super::InferenceEngine) implementations
//! (Radiance, `llama.cpp`, SGLang, MLX, Strata, and Basalt).
//!
//! Centralizes HTTP routing, `X-Aimee-Persona`/`X-Aimee-Role` header parsing,
//! Aimee memory authority lookup (degrading gracefully without memory injection
//! when the authority is unreachable), upstream forwarding, and SSE streaming
//! so individual engines only implement their bank-sync hook.

use super::ingest::{
    ConversationIngestor, IngestTelemetry, IngestTurn, IngestTurnContext, SseContentAccumulator,
    extract_assistant_reply_from_completion,
};
use super::sse_stream::{
    ChannelReader, consume_sse_hop, finish_sse_stream, post_json_cancellable, send_sse_done,
};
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
use crate::thin_client::is_authority_denied;
use anyhow::{Context, Result};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use tiny_http::{Header, Method, Response, Server, StatusCode};

/// Upstream HTTP timeout for inference requests (long enough to cover
/// cold-cache 200k-262k prefills plus multi-minute reasoning completions).
const UPSTREAM_HTTP_TIMEOUT: Duration = Duration::from_secs(1800);

/// Periodic SSE comment interval while waiting on upstream prefill so
/// intermediate proxies stay alive and dead downstream peers (`CLOSE-WAIT`)
/// are detected and propagated to cancel the upstream inference request.
const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// Minimum completion headroom (tokens) required for normal/reasoning turns so
/// an inference engine that silently clamps `max_tokens` to `max_model_len - prompt`
/// cannot trap clients in tiny reasoning-only `finish_reason: "length"` loops
/// instead of triggering context-overflow compaction.
const MIN_COMPLETION_HEADROOM_TOKENS: u64 = 4096;

/// Upper bound on caller-requested `max_tokens` enforced as required completion
/// headroom (so compaction/reasoning requests asking for 10k–32k tokens cannot
/// be silently squeezed down to ~7–8k and fail mid-`<think>` with `finish=length`
/// instead of returning HTTP 400 `context_length_exceeded` to shrink & retry).
const MAX_ENFORCED_HEADROOM_TOKENS: u64 = 16_384;

/// Short timeout for upstream `/tokenize` context-headroom preflight probes.
const TOKENIZE_PREFLIGHT_TIMEOUT: Duration = Duration::from_secs(10);

/// How long a fetched Slot 1 `NativeToolsBank` stays fresh before re-fetching
/// from `/v1/native/tools` (bypassed on `X-Aimee-Refresh-Tools: true` and
/// evicted immediately on any HTTP 401/403 authority denial).
const TOOLS_BANK_CACHE_TTL: Duration = Duration::from_secs(30);

/// In-memory cache of the last successfully fetched static Slot 0 (persona/role
/// instructions) and Slot 1 (`NativeToolsBank`) so warm turns avoid redundant
/// `/v1/native/tools` calls and transient outages never drop `native_bank_id`
/// mid-session. Evicted immediately on explicit authority denial (HTTP 401/403).
type Slot0Key = (Option<String>, Option<String>);

#[derive(Default)]
struct StaticBankFallbackCache {
    slot0: Mutex<HashMap<Slot0Key, String>>,
    tools: Mutex<Option<(Instant, NativeToolsBank)>>,
}

impl StaticBankFallbackCache {
    fn remember_slot0(&self, persona: Option<&str>, role: Option<&str>, instructions: &str) {
        if instructions.trim().is_empty() {
            return;
        }
        let mut map = self.slot0.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(
            (persona.map(str::to_string), role.map(str::to_string)),
            instructions.to_string(),
        );
    }

    fn get_slot0(&self, persona: Option<&str>, role: Option<&str>) -> Option<String> {
        let map = self.slot0.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&(persona.map(str::to_string), role.map(str::to_string)))
            .cloned()
    }

    fn remember_tools(&self, bank: &NativeToolsBank) {
        let mut guard = self.tools.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some((Instant::now(), bank.clone()));
    }

    fn get_fresh_tools(&self) -> Option<NativeToolsBank> {
        let guard = self.tools.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .filter(|(ts, _)| ts.elapsed() <= TOOLS_BANK_CACHE_TTL)
            .map(|(_, bank)| bank.clone())
    }

    fn get_fallback_tools(&self) -> Option<NativeToolsBank> {
        let guard = self.tools.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|(_, bank)| bank.clone())
    }

    fn clear(&self) {
        self.slot0.lock().unwrap_or_else(|e| e.into_inner()).clear();
        *self.tools.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// Parsed `X-Aimee-*` request headers overriding per-turn memory/tool behavior.
struct AimeeHeaders {
    persona: Option<String>,
    role: Option<String>,
    project: Option<String>,
    workspace: Option<String>,
    cwd: Option<String>,
    session_id: Option<String>,
    native_tools: bool,
    native_budget: u32,
    refresh_tools: bool,
    ingest_conversations: bool,
    explicit_skip_ingest: bool,
}

impl AimeeHeaders {
    fn from_request(req: &tiny_http::Request, policy: &MemoryPolicy) -> Self {
        let mut parsed = Self {
            persona: None,
            role: None,
            project: None,
            workspace: None,
            cwd: None,
            session_id: None,
            native_tools: policy.native_tools,
            native_budget: policy.native_budget_tokens,
            refresh_tools: false,
            ingest_conversations: policy.ingest_conversations,
            explicit_skip_ingest: false,
        };
        for h in req.headers() {
            let val = h.value.as_str().trim();
            if h.field.equiv("X-Aimee-Persona") && !val.is_empty() {
                parsed.persona = Some(val.to_string());
            } else if h.field.equiv("X-Aimee-Role") && !val.is_empty() {
                parsed.role = Some(val.to_string());
            } else if h.field.equiv("X-Aimee-Project") && !val.is_empty() {
                parsed.project = Some(val.to_string());
            } else if h.field.equiv("X-Aimee-Workspace") && !val.is_empty() {
                parsed.workspace = Some(val.to_string());
            } else if h.field.equiv("X-Aimee-Cwd") && !val.is_empty() {
                parsed.cwd = Some(val.to_string());
            } else if (h.field.equiv("X-Aimee-Session") || h.field.equiv("X-SmoothLLM-Session"))
                && !val.is_empty()
                && parsed.session_id.is_none()
            {
                parsed.session_id = Some(val.to_string());
            } else if h.field.equiv("X-Aimee-Native-Tools") {
                parsed.native_tools = matches!(val, "1" | "true" | "yes" | "on");
            } else if h.field.equiv("X-Aimee-Refresh-Tools") {
                parsed.refresh_tools = matches!(val, "1" | "true" | "yes" | "on");
            } else if h.field.equiv("X-Aimee-Ingest") {
                let lower = val.to_ascii_lowercase();
                if matches!(lower.as_str(), "0" | "false" | "no" | "off") {
                    parsed.ingest_conversations = false;
                    parsed.explicit_skip_ingest = true;
                } else if matches!(lower.as_str(), "1" | "true" | "yes" | "on") {
                    parsed.ingest_conversations = true;
                }
            } else if (h.field.equiv("X-SmoothLLM-Skip-Ingest") || h.field.equiv("X-Aimee-Internal"))
                && matches!(val.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
            {
                parsed.ingest_conversations = false;
                parsed.explicit_skip_ingest = true;
            } else if h.field.equiv("X-Aimee-Native-Budget")
                && let Ok(n) = val.parse::<u32>()
                && n >= 512
            {
                parsed.native_budget = n;
            }
        }
        parsed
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

    /// Approximate or exact token count of any out-of-band native bank
    /// attached to `body` (e.g. Radiance `native_bank_id`) that consumes
    /// `max_model_len` alongside `body["messages"]`.
    fn attached_bank_tokens(&self, _model: &str, _body: &Value) -> u64 {
        0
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

/// Returns true when the request is a conversation compaction / handoff summary
/// turn (e.g. OpenCode or Claude Code appending a summarization prompt while
/// keeping the existing tool definitions intact for KV prefix reuse).
fn is_compaction_request(body: &Value) -> bool {
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return false;
    };
    const MARKERS: &[&str] = &[
        "provide a detailed prompt for continuing our conversation",
        "focus on information that would be helpful for continuing the conversation",
        "your task is to create a detailed summary of the conversation",
        "create a detailed summary of the conversation",
        "detailed summary of the conversation",
        "summarize our conversation",
        "compaction summary",
    ];
    let check_msg = |msg: &Value| -> bool {
        match msg.get("content") {
            Some(Value::String(s)) => {
                let lower = s.to_ascii_lowercase();
                MARKERS.iter().any(|m| lower.contains(m))
            }
            Some(Value::Array(parts)) => parts.iter().any(|p| {
                p.get("text")
                    .and_then(Value::as_str)
                    .map(|s| {
                        let lower = s.to_ascii_lowercase();
                        MARKERS.iter().any(|m| lower.contains(m))
                    })
                    .unwrap_or(false)
            }),
            _ => false,
        }
    };
    // Check the last user message (OpenCode/Claude Code append the compaction
    // prompt as the final user turn) or any system message.
    if let Some(last_user) = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        && check_msg(last_user)
    {
        return true;
    }
    messages
        .iter()
        .filter(|m| matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer")))
        .any(check_msg)
}

/// Cap thinking/reasoning tokens so reasoning models (such as NemoChonk Nano /
/// Qwen4 under `reasoning-effort-map: medium=high`) cannot exhaust 100% of
/// `max_tokens` inside `<think>` blocks and return zero visible content with
/// `finish_reason=length`:
/// - Compaction/handoff turns: force `reasoning_effort = "low"` (unless already
///   none/minimal/low) and cap `thinking_budget = clamp(max_tokens / 4, 512..=4096)`.
/// - Short non-tool calls (`tools` absent/empty and `max_tokens <= 4096`, e.g.
///   background synthesis, fact extraction, title generation): default unset
///   `reasoning_effort` to `"low"` and cap `thinking_budget = clamp(max_tokens / 4, 128..=1024)`.
/// - General calls with an explicit `max_tokens` and no caller-supplied
///   `thinking_budget`: cap `thinking_budget` to at most 75% of `max_tokens`
///   (unless `reasoning_effort` is `"none"` or `"minimal"`), preserving at
///   least 25% output headroom for the final answer or tool call.
fn apply_compaction_thinking_guard(body: &mut Value) {
    let is_compaction = is_compaction_request(body);
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let explicit_max_tokens = obj
        .get("max_tokens")
        .or_else(|| obj.get("max_completion_tokens"))
        .and_then(Value::as_u64);
    let effort_is_off = obj
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .is_some_and(|s| s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("minimal"));

    if is_compaction {
        let max_tokens = explicit_max_tokens.unwrap_or(16_384);
        let cap_budget = (max_tokens / 4).clamp(512, 4096);
        let keep_existing_effort = effort_is_off
            || obj
                .get("reasoning_effort")
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case("low"));
        if !keep_existing_effort {
            obj.insert("reasoning_effort".into(), json!("low"));
        }
        let existing_budget = obj.get("thinking_budget").and_then(Value::as_u64);
        if existing_budget.is_none_or(|b| b > cap_budget) {
            obj.insert("thinking_budget".into(), json!(cap_budget));
        }
        return;
    }

    if effort_is_off {
        return;
    }
    let Some(max_tokens) = explicit_max_tokens.filter(|&m| m > 0) else {
        return;
    };
    let has_tools = obj
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|t| !t.is_empty());

    if !has_tools && max_tokens <= 4096 {
        let cap_budget = (max_tokens / 4).clamp(128, 1024).min(max_tokens / 2);
        if obj.get("reasoning_effort").is_none() {
            obj.insert("reasoning_effort".into(), json!("low"));
        }
        if obj.get("thinking_budget").is_none() && cap_budget > 0 {
            obj.insert("thinking_budget".into(), json!(cap_budget));
        }
        return;
    }

    if obj.get("thinking_budget").is_none() {
        let cap_budget = (max_tokens * 3) / 4;
        if cap_budget > 0 {
            obj.insert("thinking_budget".into(), json!(cap_budget));
        }
    }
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
        "current directory:",
        "project directory:",
        "project root:",
        "project path:",
        "workspace root:",
        "workspace path:",
        "active workspace:",
        "workspace:",
        "repository:",
        "directory:",
        "repo:",
        "cwd:",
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
                            .trim_matches(['`', '"', '\'', '<', '>'])
                            .trim_end_matches(['/', '.', ',', ';', ')']);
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

fn json_context_overflow_error(msg: &str) -> Response<std::io::Cursor<Vec<u8>>> {
    let body = serde_json::to_vec(&json!({
        "error": {
            "message": msg,
            "type": "invalid_request_error",
            "code": "context_length_exceeded"
        }
    }))
    .unwrap_or_default();
    let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    Response::from_data(body)
        .with_status_code(StatusCode(400))
        .with_header(header)
}

/// Shared runtime caches owned by a running HTTP bridge instance.
struct BridgeState {
    read_cache: Arc<ReadResultCache>,
    telemetry: Arc<NativeToolsTelemetry>,
    ingest_telemetry: Arc<IngestTelemetry>,
    ingestor: Option<Arc<ConversationIngestor>>,
    static_cache: Arc<StaticBankFallbackCache>,
    model_max_len: Mutex<HashMap<String, u64>>,
}

impl BridgeState {
    fn new() -> Self {
        Self {
            read_cache: Arc::new(ReadResultCache::new(Duration::from_secs(15), 128)),
            telemetry: Arc::new(NativeToolsTelemetry::default()),
            ingest_telemetry: Arc::new(IngestTelemetry::default()),
            ingestor: None,
            static_cache: Arc::new(StaticBankFallbackCache::default()),
            model_max_len: Mutex::new(HashMap::new()),
        }
    }

    fn with_conn(conn: Arc<Config>) -> Self {
        let mut st = Self::new();
        st.ingestor = Some(Arc::new(ConversationIngestor::spawn(
            conn,
            st.ingest_telemetry.clone(),
        )));
        st
    }

    fn remember_model_max_len(&self, model: &str, max_model_len: u64) {
        if max_model_len > 0 {
            self.model_max_len
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(model.to_string(), max_model_len);
        }
    }

    fn cached_model_max_len(&self, model: &str) -> Option<u64> {
        self.model_max_len
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(model)
            .copied()
    }
}

fn bind_nodelay_http_server(listen: &str) -> Result<Server> {
    let listener =
        std::net::TcpListener::bind(listen).with_context(|| format!("failed to bind {listen}"))?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let one: libc::c_int = 1;
        // On Linux/Unix, TCP_NODELAY set on the listening socket is inherited by
        // accepted connections, eliminating 40ms Nagle+delayed-ACK stalls on SSE streams.
        unsafe {
            libc::setsockopt(
                listener.as_raw_fd(),
                libc::IPPROTO_TCP,
                libc::TCP_NODELAY,
                (&raw const one).cast::<libc::c_void>(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            libc::setsockopt(
                listener.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_KEEPALIVE,
                (&raw const one).cast::<libc::c_void>(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
    }
    Server::from_listener(listener, None)
        .map_err(|e| anyhow::anyhow!("failed to start HTTP server on {listen}: {e}"))
}

/// Bind `listen` and serve requests through `backend` until stopped.
pub fn serve_bridge<B: BridgeBackend>(
    listen: &str,
    connection: Config,
    policy: MemoryPolicy,
    backend: B,
) -> Result<()> {
    policy.validate()?;
    let server = bind_nodelay_http_server(listen)?;
    let http = Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(UPSTREAM_HTTP_TIMEOUT)
        .tcp_nodelay(true)
        .pool_max_idle_per_host(16)
        .pool_idle_timeout(Duration::from_secs(90))
        .build()
        .context("failed to build HTTP client")?;
    let transport = if crate::thin_client::is_unix_endpoint(&connection.endpoint) {
        "unix"
    } else {
        "https"
    };
    let conn = Arc::new(connection);
    let policy = Arc::new(policy);
    let backend = Arc::new(backend);
    let state = Arc::new(BridgeState::with_conn(conn.clone()));

    eprintln!(
        "Aimee Native ({}): listening on http://{} -> {} (store={}, ingest={}, aimee_transport={})",
        backend.display_name(),
        listen,
        backend.upstream_url(),
        policy.store,
        policy.ingest_conversations,
        transport
    );

    for request in server.incoming_requests() {
        let http = http.clone();
        let conn = conn.clone();
        let policy = policy.clone();
        let backend = backend.clone();
        let state = state.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle_bridge_request_with_state(
                request,
                &http,
                &conn,
                &policy,
                backend.as_ref(),
                Some(&state),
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
    handle_bridge_request_with_state(req, http, conn, policy, backend, None)
}

fn proxy_get_request(req: tiny_http::Request, http: &Client, url: &str) -> Result<()> {
    let upstream = http.get(url).send()?;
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
    Ok(())
}

/// Token budget reserved by `aimee-native` for Slot 0/1/2 native banks when
/// advertising client-usable `max_model_len` on `GET /v1/models`.
fn advertised_native_reserve_tokens(policy: &MemoryPolicy) -> u64 {
    if policy.native_tools {
        u64::from(policy.native_budget_tokens.max(policy.limit_tokens))
    } else {
        u64::from(policy.limit_tokens)
    }
}

fn adjust_models_payload(bytes: &[u8], policy: &MemoryPolicy, state: Option<&BridgeState>) -> Option<Vec<u8>> {
    let mut parsed: Value = serde_json::from_slice(bytes).ok()?;
    let reserve = advertised_native_reserve_tokens(policy);
    let data = parsed.get_mut("data").and_then(Value::as_array_mut)?;
    let mut modified = false;
    for entry in data.iter_mut() {
        let Some(obj) = entry.as_object_mut() else {
            continue;
        };
        let raw_max = obj.get("max_model_len").and_then(Value::as_u64);
        if let (Some(id), Some(max_len)) = (obj.get("id").and_then(Value::as_str), raw_max) {
            if let Some(st) = state {
                st.remember_model_max_len(id, max_len);
            }
            if reserve > 0 && max_len > reserve.saturating_mul(2) {
                obj.insert(
                    "max_model_len".to_string(),
                    Value::from(max_len - reserve),
                );
                modified = true;
            }
        }
    }
    if modified {
        serde_json::to_vec(&parsed).ok()
    } else {
        None
    }
}

fn proxy_models_request(
    req: tiny_http::Request,
    http: &Client,
    url: &str,
    policy: &MemoryPolicy,
    state: Option<&BridgeState>,
) -> Result<()> {
    let upstream = http.get(url).send()?;
    let status = upstream.status().as_u16();
    let ct = upstream
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let mut bytes = upstream.bytes()?.to_vec();
    if status == 200
        && let Some(adjusted) = adjust_models_payload(&bytes, policy, state)
    {
        bytes = adjusted;
    }
    let header = Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).unwrap();
    req.respond(
        Response::from_data(bytes)
            .with_status_code(StatusCode(status))
            .with_header(header),
    )?;
    Ok(())
}

/// Preflight guard against context-window starvation on engines (like Radiance)
/// that silently clamp `max_tokens` to `max_model_len - prompt_tokens` instead
/// of returning HTTP 400 `context_length_exceeded`.
///
/// Runs only when a request is plausibly near the context ceiling (large raw
/// payload or already-clamped `max_tokens`), so normal turns incur zero extra
/// round-trips. If the upstream engine does not expose `/tokenize`, degrades
/// gracefully without blocking the request.
#[allow(clippy::too_many_arguments)]
fn check_context_headroom(
    http: &Client,
    base: &str,
    model: &str,
    body: &Value,
    raw_bytes: usize,
    bank_tokens: u64,
    skip_injection: bool,
    state: Option<&BridgeState>,
) -> std::result::Result<(), String> {
    let requested_max_tokens = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(Value::as_u64);
    let cached_max = state.and_then(|s| s.cached_model_max_len(model));
    let byte_threshold = match cached_max {
        // Dense hex/disassembly/JSON can tokenize at ~2 bytes/token; trigger
        // exact tokenization conservatively once raw bytes pass 1.5 * max_len.
        Some(max_len) => (max_len as usize).saturating_mul(3) / 2,
        None => 128 * 1024,
    };
    let clamped_max_tokens = !skip_injection
        && requested_max_tokens.is_some_and(|m| m > 0 && m < MAX_ENFORCED_HEADROOM_TOKENS);
    if raw_bytes < byte_threshold && !clamped_max_tokens {
        return Ok(());
    }

    let Some(messages) = body.get("messages") else {
        return Ok(());
    };
    let mut tok_req = json!({
        "model": model,
        "messages": messages,
    });
    if let Some(tools) = body.get("tools")
        && let Some(obj) = tok_req.as_object_mut()
    {
        obj.insert("tools".to_string(), tools.clone());
    }
    let Ok(resp) = http
        .post(format!("{base}/tokenize"))
        .timeout(TOKENIZE_PREFLIGHT_TIMEOUT)
        .json(&tok_req)
        .send()
    else {
        return Ok(());
    };
    if !resp.status().is_success() {
        return Ok(());
    }
    let Ok(tok_json) = resp.json::<Value>() else {
        return Ok(());
    };
    let Some(prompt_tokens) = tok_json.get("count").and_then(Value::as_u64) else {
        return Ok(());
    };
    let max_model_len = tok_json
        .get("max_model_len")
        .and_then(Value::as_u64)
        .or(cached_max)
        .unwrap_or(0);
    if max_model_len == 0 {
        return Ok(());
    }
    if let Some(st) = state {
        st.remember_model_max_len(model, max_model_len);
    }

    let total_prompt_tokens = prompt_tokens.saturating_add(bank_tokens);
    let remaining = max_model_len.saturating_sub(total_prompt_tokens);
    let required_headroom = if skip_injection {
        requested_max_tokens.unwrap_or(256).clamp(64, 512)
    } else {
        let requested_floor = requested_max_tokens
            .unwrap_or(0)
            .min(MAX_ENFORCED_HEADROOM_TOKENS);
        MIN_COMPLETION_HEADROOM_TOKENS
            .max(requested_floor)
            .min((max_model_len / 4).max(64))
    };

    if total_prompt_tokens >= max_model_len || remaining < required_headroom {
        return Err(format!(
            "This model's maximum context length is {max_model_len} tokens. However, your messages resulted in {total_prompt_tokens} tokens ({prompt_tokens} prompt + {bank_tokens} native bank), leaving only {remaining} tokens for completion (minimum required is {required_headroom})."
        ));
    }

    // When a client has already clamped `max_tokens` below minimum viable
    // reasoning headroom on a near-full conversation (>= 70% of max_model_len),
    // forwarding the starved turn only produces reasoning-only `finish=length`
    // continuation loops (`max_tokens=3899` -> `1186` -> `1024` -> abort after 2 retries).
    // Return HTTP 400 `context_length_exceeded` so the client compacts cleanly.
    if !skip_injection
        && total_prompt_tokens >= max_model_len.saturating_mul(7) / 10
        && let Some(req_max) = requested_max_tokens
        && req_max > 0
        && req_max < MIN_COMPLETION_HEADROOM_TOKENS
    {
        return Err(format!(
            "This model's maximum context length is {max_model_len} tokens. However, your messages resulted in {total_prompt_tokens} tokens ({prompt_tokens} prompt + {bank_tokens} native bank) and requested max_tokens={req_max} is below the minimum viable completion headroom ({MIN_COMPLETION_HEADROOM_TOKENS})."
        ));
    }
    Ok(())
}

fn resolve_turn_primitive(
    http: &Client,
    conn: &Config,
    policy: &MemoryPolicy,
    ctx: &MemoryContext<'_>,
    static_cache: Option<&StaticBankFallbackCache>,
) -> std::result::Result<Option<Primitive>, (u16, String)> {
    match fetch_effective_memory(http, conn, policy, ctx, None) {
        Ok(mut p) => {
            if let Some(sc) = static_cache {
                if let Some(instr) = p.instructions.as_deref() {
                    sc.remember_slot0(ctx.persona, ctx.role, instr);
                } else if let Some(cached) = sc.get_slot0(ctx.persona, ctx.role) {
                    p.instructions = Some(cached);
                }
            }
            Ok(Some(p))
        }
        Err(e) if is_authority_denied(&e) => {
            if let Some(sc) = static_cache {
                sc.clear();
            }
            Err((503, format!("Aimee memory authority denied access: {e}")))
        }
        Err(e) => {
            let cached_slot0 = static_cache.and_then(|sc| sc.get_slot0(ctx.persona, ctx.role));
            eprintln!(
                "aimee-native: memory authority unavailable; continuing without Slot 2 recall ({e})"
            );
            Ok(cached_slot0.map(|instr| Primitive {
                schema: 1,
                instructions: Some(instr),
                tool_bank: None,
                tool_bank_digest: None,
                prefetch_hints: Vec::new(),
                prefetch_context: None,
                records: Vec::new(),
            }))
        }
    }
}

fn resolve_prefetch_hints(
    http: &Client,
    conn: &Config,
    ctx: &MemoryContext<'_>,
    bank: &NativeToolsBank,
    primitive: &mut Primitive,
    state: Option<&BridgeState>,
) {
    if (ctx.project.is_none() && ctx.workspace.is_none() && ctx.cwd.is_none())
        || primitive.prefetch_hints.is_empty()
    {
        return;
    }
    let pf_calls: Vec<ParsedCliCall> = primitive
        .prefetch_hints
        .iter()
        .take(2)
        .enumerate()
        .map(|(i, h)| ParsedCliCall {
            id: format!("prefetch_{i}"),
            command: if h.kind == "path" {
                "index structure".into()
            } else {
                "index find".into()
            },
            args: vec![h.value.clone()],
        })
        .collect();
    let pf_batch: Vec<_> = pf_calls
        .iter()
        .filter_map(|c| {
            bank.lookup(&c.command)
                .filter(|spec| spec.execution == "runtime_read")
                .map(|spec| (c, spec))
        })
        .collect();
    if pf_batch.is_empty() {
        return;
    }
    let pf_res = execute_runtime_batch(
        http,
        conn,
        &pf_batch,
        512,
        state.map(|s| s.read_cache.as_ref()),
        state.map(|s| s.telemetry.as_ref()),
        ctx.project,
        ctx.workspace,
        ctx.cwd,
    );
    let mut lines = Vec::new();
    for ((call, _), val) in pf_batch.iter().zip(pf_res.iter()) {
        if val.get("error").is_none() {
            if let Some(s) = state {
                s.telemetry.prefetch_hits.fetch_add(1, Ordering::Relaxed);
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
        primitive.prefetch_context = Some(lines.join("\n"));
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_and_attach_native_tools(
    http: &Client,
    conn: &Config,
    ctx: &MemoryContext<'_>,
    model: &str,
    headers: &AimeeHeaders,
    primitive: &mut Option<Primitive>,
    body: &mut Value,
    state: Option<&BridgeState>,
) -> std::result::Result<Option<NativeToolsBank>, (u16, String)> {
    let static_cache = state.map(|s| s.static_cache.as_ref());
    let cached_fresh = if !headers.refresh_tools {
        static_cache.and_then(StaticBankFallbackCache::get_fresh_tools)
    } else {
        None
    };
    let fetched_bank = if let Some(fresh) = cached_fresh {
        Some(fresh)
    } else {
        let tools_req = ToolsFetchRequest {
            native_budget_tokens: headers.native_budget,
            ..ToolsFetchRequest::default()
        };
        match fetch_native_tools(http, conn, &tools_req) {
            Ok(bank) => {
                if let Some(sc) = static_cache {
                    sc.remember_tools(&bank);
                }
                Some(bank)
            }
            Err(e) if is_authority_denied(&e) => {
                if let Some(sc) = static_cache {
                    sc.clear();
                }
                return Err((503, format!("Aimee native tools authority denied access: {e}")));
            }
            Err(e) => {
                eprintln!(
                    "aimee-native: native tools authority unavailable; checking cached static bank ({e})"
                );
                static_cache.and_then(StaticBankFallbackCache::get_fallback_tools)
            }
        }
    };

    let Some(bank) = fetched_bank else {
        return Ok(None);
    };

    if let Some(p) = primitive.as_mut() {
        resolve_prefetch_hints(http, conn, ctx, &bank, p, state);
    }

    let rendered = render_tool_bank_for_model(model, &bank);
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
    if let Err(e) = check_combined_native_budget(headers.native_budget, slot0_tok, slot1_tok, slot2_tok)
    {
        return Err((400, format!("{e}")));
    }

    if let Some(p) = primitive.as_mut() {
        p.tool_bank = Some(rendered);
        p.tool_bank_digest = Some(bank.digest.clone());
    } else {
        *primitive = Some(Primitive {
            schema: 1,
            instructions: None,
            tool_bank: Some(rendered),
            tool_bank_digest: Some(bank.digest.clone()),
            prefetch_hints: Vec::new(),
            prefetch_context: None,
            records: Vec::new(),
        });
    }
    attach_triggered_grammar(model, &bank, body);
    inject_aimee_cli_tool(body, &bank);
    Ok(Some(bank))
}

fn handle_bridge_request_with_state<B: BridgeBackend>(
    mut req: tiny_http::Request,
    http: &Client,
    conn: &Config,
    policy: &MemoryPolicy,
    backend: &B,
    state: Option<&Arc<BridgeState>>,
) -> Result<()> {
    let base = backend.upstream_url().trim_end_matches('/');
    let path = req.url().to_string();

    if *req.method() == Method::Get && path == "/v1/native/telemetry" {
        let mut snap = state
            .map(|s| s.telemetry.snapshot())
            .unwrap_or_else(|| NativeToolsTelemetry::default().snapshot());
        let ingest_snap = state
            .map(|s| s.ingest_telemetry.snapshot())
            .unwrap_or_else(|| IngestTelemetry::default().snapshot());
        if let Some(obj) = snap.as_object_mut() {
            obj.insert("conversation_ingest".into(), ingest_snap);
            obj.insert(
                "ingest_conversations_enabled".into(),
                Value::Bool(policy.ingest_conversations),
            );
            obj.insert(
                "aimee_transport".into(),
                Value::String(
                    if crate::thin_client::is_unix_endpoint(&conn.endpoint) {
                        "unix".to_string()
                    } else {
                        "https".to_string()
                    },
                ),
            );
        }
        let bytes = serde_json::to_vec(&snap).unwrap_or_default();
        let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
        req.respond(
            Response::from_data(bytes)
                .with_status_code(StatusCode(200))
                .with_header(header),
        )?;
        return Ok(());
    }

    if *req.method() == Method::Get && path == "/v1/models" {
        return proxy_models_request(
            req,
            http,
            &format!("{base}{path}"),
            policy,
            state.map(Arc::as_ref),
        );
    }

    let is_passthrough_get = matches!(path.as_str(), "/health" | "/v1/health")
        || backend.extra_get_routes().iter().any(|r| *r == path);
    if *req.method() == Method::Get && is_passthrough_get {
        return proxy_get_request(req, http, &format!("{base}{path}"));
    }

    if *req.method() == Method::Post
        && matches!(path.as_str(), "/v1/chat/completions" | "/chat/completions")
    {
        let mut headers = AimeeHeaders::from_request(&req, policy);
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
        sanitize_empty_assistant_messages(&mut body);
        let skip_injection = is_short_utility_request(&body);
        let task_hint = extract_task_hint(&body);
        if headers.project.is_none() || headers.cwd.is_none() {
            let (inferred_project, inferred_cwd) = extract_project_hint(&body);
            if headers.project.is_none() {
                headers.project = inferred_project;
            }
            if headers.cwd.is_none() {
                headers.cwd = inferred_cwd;
            }
        }
        let ctx = MemoryContext {
            query: task_hint.as_deref(),
            persona: headers.persona.as_deref(),
            role: headers.role.as_deref(),
            project: headers.project.as_deref(),
            workspace: headers.workspace.as_deref(),
            cwd: headers.cwd.as_deref(),
        };
        // Snapshot client-supplied messages *before* native-bank / tool-bank
        // attachment so injected memory preambles are never echoed back into Aimee.
        let ingest_ctx = if headers.ingest_conversations && !skip_injection {
            state.and_then(|s| s.ingestor.as_ref()).map(|_| IngestTurnContext {
                session_id: headers.session_id.clone(),
                model: model.clone(),
                messages: body
                    .get("messages")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default(),
                project: headers.project.clone(),
                workspace: headers.workspace.clone(),
                cwd: headers.cwd.clone(),
            })
        } else {
            if (policy.ingest_conversations || headers.explicit_skip_ingest)
                && let Some(st) = state
            {
                st.ingest_telemetry.skipped.fetch_add(1, Ordering::Relaxed);
            }
            None
        };

        let mut primitive = if skip_injection {
            None
        } else {
            match resolve_turn_primitive(
                http,
                conn,
                policy,
                &ctx,
                state.map(|s| s.static_cache.as_ref()),
            ) {
                Ok(p) => p,
                Err((status, msg)) => {
                    req.respond(json_error(status, &msg))?;
                    return Ok(());
                }
            }
        };

        let active_tools_bank = if headers.native_tools && !skip_injection {
            match resolve_and_attach_native_tools(
                http,
                conn,
                &ctx,
                &model,
                &headers,
                &mut primitive,
                &mut body,
                state.map(Arc::as_ref),
            ) {
                Ok(bank) => bank,
                Err((status, msg)) => {
                    req.respond(json_error(status, &msg))?;
                    return Ok(());
                }
            }
        } else {
            None
        };

        if let Some(ref primitive) = primitive
            && let Err(e) = backend.prepare_and_attach(http, &model, primitive, &mut body)
        {
            req.respond(json_error(
                502,
                &format!("{} native-bank prepare failed: {e}", backend.display_name()),
            ))?;
            return Ok(());
        }
        let bank_tokens = backend.attached_bank_tokens(&model, &body);
        if let Err(overflow_msg) = check_context_headroom(
            http,
            base,
            &model,
            &body,
            raw.len(),
            bank_tokens,
            skip_injection,
            state.map(Arc::as_ref),
        ) {
            req.respond(json_context_overflow_error(&overflow_msg))?;
            return Ok(());
        }
        apply_compaction_thinking_guard(&mut body);
        if std::env::var_os("AIMEE_NATIVE_DEBUG_PREFIX").is_some() {
            log_prefix_fingerprint(&body);
        }

        let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        if let Some(bank) = active_tools_bank {
            return run_hybrid_cli_loop(
                req,
                http,
                conn,
                &format!("{base}{path}"),
                &model,
                bank,
                body,
                is_stream,
                state.cloned(),
                headers.project,
                headers.workspace,
                headers.cwd,
                ingest_ctx,
            );
        }

        let payload = serde_json::to_vec(&body)?;
        let cancel = Arc::new(AtomicBool::new(false));
        let upstream = post_json_cancellable(
            http,
            &format!("{base}{path}"),
            &payload,
            cancel.clone(),
            UPSTREAM_HTTP_TIMEOUT,
        )?;
        let status = upstream.status;
        let ct = upstream.content_type.clone();
        let header = Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).unwrap();
        if status == 200 && upstream.is_event_stream() {
            let (tx, rx) = mpsc::channel::<Vec<u8>>();
            let mut body_reader = upstream.body;
            let cancel_bg = cancel.clone();
            let ingestor_bg = ingest_ctx
                .as_ref()
                .and_then(|_| state.and_then(|s| s.ingestor.clone()));
            std::thread::spawn(move || {
                let mut acc = ingest_ctx.as_ref().map(|_| SseContentAccumulator::default());
                let mut buf = [0u8; 16384];
                while !cancel_bg.load(Ordering::Acquire) {
                    match body_reader.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            if let Some(ref mut a) = acc {
                                a.push_chunk(&buf[..n]);
                            }
                            if tx.send(buf[..n].to_vec()).is_err() {
                                cancel_bg.store(true, Ordering::Release);
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                if !cancel_bg.load(Ordering::Acquire)
                    && let (Some(ctx), Some(ing), Some(a)) = (ingest_ctx, ingestor_bg, acc)
                {
                    let reply = a.finish();
                    if !reply.is_empty() {
                        ing.enqueue(IngestTurn {
                            ctx,
                            assistant_reply: reply,
                        });
                    }
                }
            });
            let response = Response::new(
                StatusCode(200),
                vec![header],
                ChannelReader::with_keepalive(rx, SSE_KEEPALIVE_INTERVAL, cancel),
                None,
                None,
            );
            req.respond(response)?;
            return Ok(());
        }
        if status == 200
            && let (Some(ctx), Some(ing)) =
                (ingest_ctx, state.and_then(|s| s.ingestor.clone()))
        {
            let bytes = upstream.read_all_bytes()?;
            let response = Response::from_data(bytes.clone())
                .with_status_code(StatusCode(status))
                .with_header(header);
            req.respond(response)?;
            if let Ok(parsed) = serde_json::from_slice::<Value>(&bytes)
                && let Some(reply) = extract_assistant_reply_from_completion(&parsed)
            {
                ing.enqueue(IngestTurn {
                    ctx,
                    assistant_reply: reply,
                });
            }
            return Ok(());
        }
        let response = Response::new(StatusCode(status), vec![header], upstream.body, None, None);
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
    if as_sse
        && status == 200
        && let Some(v) = parsed
    {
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

enum HopAction {
    Finish,
    Continue,
}

/// Shared single-hop classifier and executor used by both live SSE streaming
/// and non-streaming JSON hybrid loops. Returns [`HopAction::Continue`] after
/// mutating `body["messages"]` with in-runtime tool results, or [`HopAction::Finish`]
/// when the turn is complete or must pass through to the client.
#[allow(clippy::too_many_arguments)]
fn classify_and_execute_hop(
    http: &Client,
    conn: &Config,
    bank: &NativeToolsBank,
    dialect: ModelToolDialect,
    guard: &mut HybridLoopGuard,
    resp_json: &Value,
    body: &mut Value,
    state: Option<&BridgeState>,
    project: Option<&str>,
    workspace: Option<&str>,
    cwd: Option<&str>,
) -> HopAction {
    let raw_tool_calls = resp_json
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("tool_calls"))
        .and_then(|t| t.as_array())
        .filter(|a| !a.is_empty())
        .cloned();

    let calls = extract_cli_calls_from_completion(resp_json);
    if calls.is_empty() {
        return HopAction::Finish;
    }

    // Never swallow a mixed structured batch that also includes a client tool (e.g. Bash/Read).
    if let Some(ref raw_tcs) = raw_tool_calls
        && raw_tcs.len() != calls.len()
    {
        if let Some(s) = state {
            s.telemetry.passthrough_returns.fetch_add(1, Ordering::Relaxed);
        }
        return HopAction::Finish;
    }

    // If any call is unknown or client-passthrough (e.g. git, delegate),
    // return immediately to Aimee / the caller without executing in-runtime.
    let mut specs = Vec::with_capacity(calls.len());
    for call in &calls {
        match bank.lookup(&call.command) {
            Some(spec) if is_runtime_executable(spec) => specs.push(spec),
            _ => {
                if let Some(s) = state {
                    s.telemetry.passthrough_returns.fetch_add(1, Ordering::Relaxed);
                }
                return HopAction::Finish;
            }
        }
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
            observations.push(dialect.wrap_tool_response(&obs_str));
        }
        Ok(()) => {
            if let Some(s) = state {
                s.telemetry.runtime_read_hops.fetch_add(1, Ordering::Relaxed);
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
                        if let Some(s) = state {
                            s.telemetry.dedup_intercepts.fetch_add(1, Ordering::Relaxed);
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
                    state.map(|s| s.read_cache.as_ref()),
                    state.map(|s| s.telemetry.as_ref()),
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
                observations.push(dialect.wrap_tool_response(&obs_str));
            }
        }
    }

    let Some(messages) = body.get_mut("messages").and_then(|m| m.as_array_mut()) else {
        return HopAction::Finish;
    };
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
        let content_for_history = if assistant_clean.trim().is_empty() {
            "...".to_string()
        } else {
            assistant_clean
        };
        messages.push(json!({"role": "assistant", "content": content_for_history}));
        messages.push(json!({"role": "user", "content": observations.join("\n")}));
    }
    HopAction::Continue
}

/// Bounded hybrid CLI loop supporting both `stream: false` and true live
/// incremental SSE `stream: true`: executes in-runtime calls concurrently
/// (fan-out, batch = 1 hop) via enrolled Aimee endpoints with short-TTL caching,
/// prunes completed thinking blocks, enforces dedup + `max_hops`, and streams
/// safe tokens live while holding back raw tool-call triggers and structured
/// `tool_calls` until classified.
#[allow(clippy::too_many_arguments)]
fn run_hybrid_cli_loop(
    req: tiny_http::Request,
    http: &Client,
    conn: &Config,
    upstream_url: &str,
    model: &str,
    bank: NativeToolsBank,
    mut body: Value,
    as_sse: bool,
    state: Option<Arc<BridgeState>>,
    project: Option<String>,
    workspace: Option<String>,
    cwd: Option<String>,
    ingest_ctx: Option<IngestTurnContext>,
) -> Result<()> {
    if let Some(ref s) = state {
        s.telemetry.turns_total.fetch_add(1, Ordering::Relaxed);
    }
    let mut guard = HybridLoopGuard::from_policy(&bank.loop_policy);
    let dialect = detect_dialect(model);

    if as_sse {
        let cancel = Arc::new(AtomicBool::new(false));
        let first_payload = serde_json::to_vec(&body)?;
        let first = post_json_cancellable(
            http,
            upstream_url,
            &first_payload,
            cancel.clone(),
            UPSTREAM_HTTP_TIMEOUT,
        )?;
        let status = first.status;
        let is_event_stream = first.is_event_stream();
        if status != 200 {
            let bytes = first.read_all_bytes()?;
            return respond_completion_or_sse(req, status, bytes, None, false);
        }
        if is_event_stream {
            let (tx, rx) = mpsc::channel::<Vec<u8>>();
            let http = http.clone();
            let conn = conn.clone();
            let upstream_url = upstream_url.to_string();
            let model = model.to_string();
            let cancel_bg = cancel.clone();
            std::thread::spawn(move || {
                let mut current = first.body;
                let mut emitted_role = false;
                loop {
                    if cancel_bg.load(Ordering::Acquire) {
                        return;
                    }
                    let outcome = match consume_sse_hop(current, &model, &tx, &mut emitted_role) {
                        Ok(o) => o,
                        Err(_) => {
                            if !cancel_bg.load(Ordering::Acquire) {
                                send_sse_done(&tx);
                            }
                            return;
                        }
                    };
                    if cancel_bg.load(Ordering::Acquire) {
                        return;
                    }
                    match classify_and_execute_hop(
                        &http,
                        &conn,
                        &bank,
                        dialect,
                        &mut guard,
                        &outcome.completion,
                        &mut body,
                        state.as_deref(),
                        project.as_deref(),
                        workspace.as_deref(),
                        cwd.as_deref(),
                    ) {
                        HopAction::Finish => {
                            if !cancel_bg.load(Ordering::Acquire) {
                                finish_sse_stream(&tx, &outcome, &mut emitted_role);
                                if let (Some(ctx), Some(ing)) = (
                                    ingest_ctx.as_ref(),
                                    state.as_deref().and_then(|s| s.ingestor.as_ref()),
                                ) && let Some(reply) =
                                    extract_assistant_reply_from_completion(&outcome.completion)
                                {
                                    ing.enqueue(IngestTurn {
                                        ctx: ctx.clone(),
                                        assistant_reply: reply,
                                    });
                                }
                            }
                            return;
                        }
                        HopAction::Continue => {
                            if cancel_bg.load(Ordering::Acquire) {
                                return;
                            }
                            let Ok(payload) = serde_json::to_vec(&body) else {
                                send_sse_done(&tx);
                                return;
                            };
                            match post_json_cancellable(
                                &http,
                                &upstream_url,
                                &payload,
                                cancel_bg.clone(),
                                UPSTREAM_HTTP_TIMEOUT,
                            ) {
                                Ok(resp) if (200..300).contains(&resp.status) => {
                                    current = resp.body;
                                }
                                _ => {
                                    if !cancel_bg.load(Ordering::Acquire) {
                                        send_sse_done(&tx);
                                    }
                                    return;
                                }
                            }
                        }
                    }
                }
            });
            let header =
                Header::from_bytes(&b"Content-Type"[..], &b"text/event-stream"[..]).unwrap();
            let response = Response::new(
                StatusCode(200),
                vec![header],
                ChannelReader::with_keepalive(rx, SSE_KEEPALIVE_INTERVAL, cancel),
                None,
                None,
            );
            req.respond(response)?;
            return Ok(());
        }
        // Fallback when upstream ignores `stream: true` and replies with JSON.
        let bytes = first.read_all_bytes()?;
        let resp_json: Value = match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(_) => return respond_completion_or_sse(req, status, bytes, None, true),
        };
        if matches!(
            classify_and_execute_hop(
                http,
                conn,
                &bank,
                dialect,
                &mut guard,
                &resp_json,
                &mut body,
                state.as_deref(),
                project.as_deref(),
                workspace.as_deref(),
                cwd.as_deref(),
            ),
            HopAction::Finish
        ) {
            if let (Some(ctx), Some(ing)) = (
                ingest_ctx,
                state.as_deref().and_then(|s| s.ingestor.as_ref()),
            ) && let Some(reply) = extract_assistant_reply_from_completion(&resp_json)
            {
                ing.enqueue(IngestTurn {
                    ctx,
                    assistant_reply: reply,
                });
            }
            return respond_completion_or_sse(req, status, bytes, Some(&resp_json), true);
        }
        if let Some(obj) = body.as_object_mut() {
            obj.insert("stream".into(), Value::Bool(false));
        }
    }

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

        if matches!(
            classify_and_execute_hop(
                http,
                conn,
                &bank,
                dialect,
                &mut guard,
                &resp_json,
                &mut body,
                state.as_deref(),
                project.as_deref(),
                workspace.as_deref(),
                cwd.as_deref(),
            ),
            HopAction::Finish
        ) {
            if let (Some(ctx), Some(ing)) = (
                ingest_ctx,
                state.as_deref().and_then(|s| s.ingestor.as_ref()),
            ) && let Some(reply) = extract_assistant_reply_from_completion(&resp_json)
            {
                ing.enqueue(IngestTurn {
                    ctx,
                    assistant_reply: reply,
                });
            }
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

/// Ensure every `"role": "assistant"` message in `body["messages"]` carries
/// either non-empty `content` or at least one `tool_calls` entry. Strict Jinja
/// chat templates (such as Mistral Tekken v15 / NemoChonk) raise HTTP 400
/// (`Assistant message must have content or tool calls.`) on reasoning-only or
/// cancelled assistant turns whose `content` is null/empty and `tool_calls` is
/// absent or empty. Preserving the turn with a minimal placeholder avoids
/// breaking strict user/assistant role alternation.
fn sanitize_empty_assistant_messages(body: &mut Value) {
    let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for msg in msgs.iter_mut() {
        let Some(obj) = msg.as_object_mut() else {
            continue;
        };
        if obj.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let has_tool_calls = obj
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty());
        if has_tool_calls {
            continue;
        }
        if obj
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|arr| arr.is_empty())
        {
            obj.remove("tool_calls");
        }
        let has_content = match obj.get("content") {
            Some(Value::String(s)) => !s.trim().is_empty(),
            Some(Value::Array(parts)) => parts.iter().any(|part| {
                if part.get("type").and_then(Value::as_str) == Some("text") {
                    part.get("text")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty())
                } else {
                    true
                }
            }),
            _ => false,
        };
        if !has_content {
            obj.insert("content".into(), Value::String("...".to_string()));
        }
    }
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
    fn compaction_thinking_guard_caps_reasoning_while_preserving_tools() {
        let mut body = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 16597,
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "messages": [
                {"role": "system", "content": "You are an engineer."},
                {"role": "user", "content": "Provide a detailed prompt for continuing our conversation above. Focus on information that would be helpful for continuing the conversation."}
            ]
        });
        assert!(is_compaction_request(&body));
        apply_compaction_thinking_guard(&mut body);
        assert_eq!(body["reasoning_effort"], "low");
        assert_eq!(body["thinking_budget"], 4096);

        let mut tight = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 8000,
            "messages": [
                {"role": "user", "content": "Summarize our conversation so far."}
            ]
        });
        apply_compaction_thinking_guard(&mut tight);
        assert_eq!(tight["reasoning_effort"], "low");
        assert_eq!(tight["thinking_budget"], 2000);

        let mut normal = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 32768,
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "messages": [
                {"role": "user", "content": "Implement the parser fix."}
            ]
        });
        assert!(!is_compaction_request(&normal));
        apply_compaction_thinking_guard(&mut normal);
        assert!(normal.get("reasoning_effort").is_none());
        assert_eq!(normal["thinking_budget"], 24576);

        let mut short_synth = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 2048,
            "messages": [
                {"role": "system", "content": "Extract structured JSON facts."},
                {"role": "user", "content": "Turn transcript..."}
            ]
        });
        assert!(!is_compaction_request(&short_synth));
        apply_compaction_thinking_guard(&mut short_synth);
        assert_eq!(short_synth["reasoning_effort"], "low");
        assert_eq!(short_synth["thinking_budget"], 512);

        let mut caller_budget = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 2048,
            "thinking_budget": 1000,
            "messages": [{"role": "user", "content": "Custom budget"}]
        });
        apply_compaction_thinking_guard(&mut caller_budget);
        assert_eq!(caller_budget["thinking_budget"], 1000);

        let mut no_think = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 2048,
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Fast reply"}]
        });
        apply_compaction_thinking_guard(&mut no_think);
        assert_eq!(no_think["reasoning_effort"], "none");
        assert!(no_think.get("thinking_budget").is_none());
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

    #[test]
    fn static_cache_serves_fresh_tools_and_clears_on_denial() {
        use crate::native_tools::{LoopPolicy, NativeToolCommand};
        let cache = StaticBankFallbackCache::default();
        cache.remember_slot0(Some("eng"), None, "Persona instructions");
        let bank = NativeToolsBank {
            schema: 1,
            surface: "cli".into(),
            profile: "agent".into(),
            generation: 1,
            digest: format!("sha256:{}", "a".repeat(64)),
            budget_tokens: 768,
            token_estimate: 100,
            truncated: false,
            commands: vec![NativeToolCommand {
                cmd: "aimee index find".into(),
                group: "index".into(),
                verb: "find".into(),
                method: "index.find".into(),
                usage: None,
                summary: "Find symbol".into(),
                tier: "agent".into(),
                execution: "runtime_read".into(),
            }],
            loop_policy: LoopPolicy::default(),
            exemplars: Vec::new(),
            grammar_ebnf: None,
        };
        cache.remember_tools(&bank);
        assert_eq!(
            cache.get_slot0(Some("eng"), None).as_deref(),
            Some("Persona instructions")
        );
        assert_eq!(cache.get_fresh_tools().as_ref(), Some(&bank));
        assert_eq!(cache.get_fallback_tools().as_ref(), Some(&bank));

        cache.clear();
        assert!(cache.get_slot0(Some("eng"), None).is_none());
        assert!(cache.get_fresh_tools().is_none());
        assert!(cache.get_fallback_tools().is_none());
    }

    #[test]
    fn live_sse_hybrid_loop_streams_multi_hop_and_passthrough_without_leaking_raw_tools() {
        use crate::native_tools::{LoopPolicy, NativeToolCommand};
        use std::sync::atomic::AtomicUsize;

        let bank = NativeToolsBank {
            schema: 1,
            surface: "cli".into(),
            profile: "agent".into(),
            generation: 1,
            digest: format!("sha256:{}", "b".repeat(64)),
            budget_tokens: 768,
            token_estimate: 100,
            truncated: false,
            commands: vec![NativeToolCommand {
                cmd: "aimee index find".into(),
                group: "index".into(),
                verb: "find".into(),
                method: "index.find".into(),
                usage: None,
                summary: "Find symbol".into(),
                tier: "agent".into(),
                execution: "runtime_read".into(),
            }],
            loop_policy: LoopPolicy::default(),
            exemplars: Vec::new(),
            grammar_ebnf: None,
        };

        // Mock upstream that streams SSE across 2 hops for Turn 1 (raw runtime_read
        // tool call -> redirect/error -> final answer) and 1 hop for Turn 2 (Bash passthrough).
        let upstream = Server::http("127.0.0.1:0").unwrap();
        let upstream_url = format!("http://{}/v1/chat/completions", upstream.server_addr().to_ip().unwrap());
        let saw_stream_true = Arc::new(AtomicUsize::new(0));
        let saw_bg = saw_stream_true.clone();
        std::thread::spawn(move || {
            for (idx, mut req) in upstream.incoming_requests().take(3).enumerate() {
                let mut raw = Vec::new();
                let _ = req.as_reader().read_to_end(&mut raw);
                let body: Value = serde_json::from_slice(&raw).unwrap();
                if body.get("stream").and_then(Value::as_bool) == Some(true) {
                    saw_bg.fetch_add(1, Ordering::SeqCst);
                }
                let sse_header =
                    Header::from_bytes(&b"Content-Type"[..], &b"text/event-stream"[..]).unwrap();
                let payload = match idx {
                    // Turn 1, Hop 1: reasoning + split raw Qwen tool call (must be intercepted, not leaked!)
                    0 => concat!(
                        "data: {\"id\":\"t1\",\"model\":\"qwen4-35b-a3b\",\"created\":1,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"thinking...\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"t1\",\"model\":\"qwen4-35b-a3b\",\"created\":1,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<tool\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"t1\",\"model\":\"qwen4-35b-a3b\",\"created\":1,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"_call><function=aimee_cli><parameter=command>index find</parameter><parameter=args>[\\\"foo\\\"]</parameter></function></tool_call>\"},\"finish_reason\":\"stop\"}]}\n\n",
                        "data: [DONE]\n\n"
                    ),
                    // Turn 1, Hop 2: final streamed answer
                    1 => concat!(
                        "data: {\"id\":\"t1\",\"model\":\"qwen4-35b-a3b\",\"created\":1,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Final \"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"t1\",\"model\":\"qwen4-35b-a3b\",\"created\":1,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer!\"},\"finish_reason\":\"stop\"}]}\n\n",
                        "data: [DONE]\n\n"
                    ),
                    // Turn 2: mixed structured client (`Bash`) + `aimee_cli` batch must pass through intact
                    _ => concat!(
                        "data: {\"id\":\"t2\",\"model\":\"qwen4-35b-a3b\",\"created\":2,\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_bash\",\"type\":\"function\",\"function\":{\"name\":\"Bash\",\"arguments\":\"{\\\"cmd\\\":\\\"ls\\\"}\"}},{\"index\":1,\"id\":\"call_cli\",\"type\":\"function\",\"function\":{\"name\":\"aimee_cli\",\"arguments\":\"{\\\"command\\\":\\\"index find\\\",\\\"args\\\":[\\\"bar\\\"]}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                        "data: [DONE]\n\n"
                    ),
                };
                let _ = req.respond(Response::from_string(payload).with_header(sse_header));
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
        let state = Arc::new(BridgeState::new());
        let state_bg = state.clone();
        let bank_bg = bank.clone();
        let upstream_bg = upstream_url.clone();
        std::thread::spawn(move || {
            for req in bridge.incoming_requests().take(2) {
                let body = json!({
                    "model": "qwen4-35b-a3b",
                    "stream": true,
                    "messages": [{"role": "user", "content": "find foo"}]
                });
                let _ = run_hybrid_cli_loop(
                    req,
                    &http_bg,
                    &conn,
                    &upstream_bg,
                    "qwen4-35b-a3b",
                    bank_bg.clone(),
                    body,
                    true,
                    Some(state_bg.clone()),
                    None,
                    None,
                    None,
                    None,
                );
            }
        });

        let client = Client::new();
        // Turn 1: live SSE streams reasoning + final answer across 2 hops without leaking <tool_call>.
        let resp1 = client.post(format!("{bridge_url}/v1/chat/completions")).send().unwrap();
        assert_eq!(resp1.status().as_u16(), 200);
        assert!(
            resp1
                .headers()
                .get("content-type")
                .unwrap()
                .to_str()
                .unwrap()
                .contains("text/event-stream")
        );
        let text1 = resp1.text().unwrap();
        assert!(text1.contains("\"reasoning_content\":\"thinking...\""));
        assert!(text1.contains("\"content\":\"Final \""));
        assert!(text1.contains("\"content\":\"answer!\""));
        assert!(text1.contains("data: [DONE]"));
        assert!(!text1.contains("<tool_call>"));
        assert!(!text1.contains("<function=aimee_cli>"));

        // Turn 2: mixed `Bash` + `aimee_cli` batch passes through intact on the SSE stream.
        let resp2 = client.post(format!("{bridge_url}/v1/chat/completions")).send().unwrap();
        assert_eq!(resp2.status().as_u16(), 200);
        let text2 = resp2.text().unwrap();
        assert!(text2.contains("\"name\":\"Bash\""));
        assert!(text2.contains("\"name\":\"aimee_cli\""));
        assert!(text2.contains("\"finish_reason\":\"tool_calls\""));
        assert!(text2.contains("data: [DONE]"));

        // Every upstream hop kept `stream: true`!
        assert_eq!(saw_stream_true.load(Ordering::SeqCst), 3);
        assert_eq!(state.telemetry.runtime_read_hops.load(Ordering::Relaxed), 1);
        assert_eq!(state.telemetry.passthrough_returns.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn sanitize_empty_assistant_messages_repairs_empty_turns_and_preserves_valid_ones() {
        let mut body = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null},
                {"role": "user", "content": "next"},
                {"role": "assistant", "content": "", "tool_calls": [], "reasoning_content": "thought"},
                {"role": "user", "content": "third"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                {"role": "assistant", "content": "real answer"},
                {"role": "user", "content": "fourth"},
                {"role": "assistant", "content": [{"type": "text", "text": "   "}]}
            ]
        });
        sanitize_empty_assistant_messages(&mut body);
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs[1]["content"], "...");
        assert_eq!(msgs[3]["content"], "...");
        assert_eq!(msgs[3]["reasoning_content"], "thought");
        assert!(msgs[3].get("tool_calls").is_none());
        assert!(msgs[5]["content"].is_null());
        assert_eq!(msgs[5]["tool_calls"].as_array().unwrap().len(), 1);
        assert_eq!(msgs[7]["content"], "real answer");
        assert_eq!(msgs[9]["content"], "...");
    }

    #[test]
    fn models_endpoint_subtracts_native_bank_reserve_from_max_model_len() {
        let policy = MemoryPolicy::new("all", 2048)
            .unwrap()
            .with_native_tools(true, 16384)
            .unwrap();
        let state = BridgeState::new();
        let raw = serde_json::to_vec(&json!({
            "object": "list",
            "data": [
                {"id": "nemochonk-nano-95b", "max_model_len": 262144},
                {"id": "tiny-test", "max_model_len": 8192}
            ]
        }))
        .unwrap();
        let adjusted = adjust_models_payload(&raw, &policy, Some(&state)).unwrap();
        let v: Value = serde_json::from_slice(&adjusted).unwrap();
        assert_eq!(v["data"][0]["max_model_len"], 245760);
        // Small models (<= 2 * reserve) are left untouched to avoid underflow.
        assert_eq!(v["data"][1]["max_model_len"], 8192);
        // Raw max_model_len is cached for headroom enforcement.
        assert_eq!(state.cached_model_max_len("nemochonk-nano-95b"), Some(262144));
    }

    #[test]
    fn context_headroom_guard_rejects_dead_zone_and_allows_healthy_turns() {
        let upstream = Server::http("127.0.0.1:0").unwrap();
        let base = format!("http://{}", upstream.server_addr().to_ip().unwrap());
        let tokenize_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits_bg = tokenize_hits.clone();

        std::thread::spawn(move || {
            for mut req in upstream.incoming_requests().take(5) {
                let mut raw = Vec::new();
                req.as_reader().read_to_end(&mut raw).unwrap();
                let hit = hits_bg.fetch_add(1, Ordering::SeqCst);
                let count = match hit {
                    0 => 259950,
                    1 => 252242,
                    2 => 247344,
                    3 => 207706,
                    _ => 200000,
                };
                let resp = serde_json::to_vec(&json!({
                    "count": count,
                    "max_model_len": 262144,
                    "tokens": []
                }))
                .unwrap();
                let h = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
                req.respond(Response::from_data(resp).with_header(h)).unwrap();
            }
        });

        let http = Client::new();
        let state = BridgeState::new();
        state.remember_model_max_len("nemochonk-nano-95b", 262144);

        // Normal short turn: fast path skips /tokenize completely.
        let short_body = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 32768,
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(
            check_context_headroom(
                &http,
                &base,
                "nemochonk-nano-95b",
                &short_body,
                128,
                1976,
                false,
                Some(&state)
            )
            .is_ok()
        );
        assert_eq!(tokenize_hits.load(Ordering::SeqCst), 0);

        // Dead-zone turn (259950 + 1976 = 261926 -> only 218 tokens left < 4096):
        // triggers /tokenize (both via clamped max_tokens=2194 and large raw_bytes)
        // and rejects with OpenAI-standard maximum context length message.
        let dead_zone_body = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 2194,
            "messages": [{"role": "user", "content": "huge session"}]
        });
        let err = check_context_headroom(
            &http,
            &base,
            "nemochonk-nano-95b",
            &dead_zone_body,
            500_000,
            1976,
            false,
            Some(&state),
        )
        .unwrap_err();
        assert!(err.contains("maximum context length is 262144 tokens"));
        assert!(err.contains("261926 tokens"));
        assert_eq!(tokenize_hits.load(Ordering::SeqCst), 1);

        // Compaction squeeze (252242 + 1976 = 254218 -> 7926 left < requested 9902):
        // rejected with 400 context_length_exceeded so OpenCode's compaction loop
        // shrinks the history and retries instead of failing with finish=length.
        let squeezed_compaction = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 9902,
            "messages": [{"role": "user", "content": "summarize session"}]
        });
        let err2 = check_context_headroom(
            &http,
            &base,
            "nemochonk-nano-95b",
            &squeezed_compaction,
            500_000,
            1976,
            false,
            Some(&state),
        )
        .unwrap_err();
        assert!(err2.contains("maximum context length is 262144 tokens"));
        assert!(err2.contains("minimum required is 9902"));
        assert_eq!(tokenize_hits.load(Ordering::SeqCst), 2);

        // Client-starved continuation turn (247344 + 1976 = 249320 >= 80% of 262144,
        // remaining 12824 >= 4096, yet client clamped max_tokens=1186 < 4096):
        // rejected with 400 context_length_exceeded so OpenCode triggers auto-compaction
        // instead of burning two 1186/1024-token reasoning continuations and aborting.
        let starved_continuation = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 1186,
            "messages": [{"role": "user", "content": "continue"}]
        });
        let err3 = check_context_headroom(
            &http,
            &base,
            "nemochonk-nano-95b",
            &starved_continuation,
            500_000,
            1976,
            false,
            Some(&state),
        )
        .unwrap_err();
        assert!(err3.contains("maximum context length is 262144 tokens"));
        assert!(err3.contains("max_tokens=1186"));
        assert_eq!(tokenize_hits.load(Ordering::SeqCst), 3);

        // Client-starved continuation at 79.2% context (207706 + 1976 = 209682 >= 70% of 262144)
        // with max_tokens=3899 < 4096 must also trigger HTTP 400 context_length_exceeded.
        let starved_79pct = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 3899,
            "messages": [{"role": "user", "content": "continue"}]
        });
        let err4 = check_context_headroom(
            &http,
            &base,
            "nemochonk-nano-95b",
            &starved_79pct,
            500_000,
            1976,
            false,
            Some(&state),
        )
        .unwrap_err();
        assert!(err4.contains("max_tokens=3899"));
        assert_eq!(tokenize_hits.load(Ordering::SeqCst), 4);

        // Large-byte turn that actually fits comfortably (200000 + 1976 = 201976 -> 60168 left):
        // allowed cleanly.
        let healthy_large_body = json!({
            "model": "nemochonk-nano-95b",
            "max_tokens": 32768,
            "messages": [{"role": "user", "content": "large but ok"}]
        });
        assert!(
            check_context_headroom(
                &http,
                &base,
                "nemochonk-nano-95b",
                &healthy_large_body,
                500_000,
                1976,
                false,
                Some(&state),
            )
            .is_ok()
        );
        assert_eq!(tokenize_hits.load(Ordering::SeqCst), 5);
    }

    #[test]
    fn bridge_ingests_json_and_sse_turns_and_honors_skip_header() {
        let upstream = Server::http("127.0.0.1:0").unwrap();
        let upstream_url = format!("http://{}", upstream.server_addr().to_ip().unwrap());
        std::thread::spawn(move || {
            for mut req in upstream.incoming_requests().take(3) {
                let mut raw = Vec::new();
                let _ = req.as_reader().read_to_end(&mut raw);
                let body: Value = serde_json::from_slice(&raw).unwrap_or_default();
                let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                if is_stream {
                    let sse = concat!(
                        "data: {\"id\":\"s1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Streamed \"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"reply!\"},\"finish_reason\":\"stop\"}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let hdr = Header::from_bytes(&b"Content-Type"[..], &b"text/event-stream"[..]).unwrap();
                    let _ = req.respond(Response::from_string(sse).with_header(hdr));
                } else {
                    let reply = json!({
                        "id": "j1",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "JSON reply!"}, "finish_reason": "stop"}]
                    });
                    let hdr = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
                    let _ = req.respond(Response::from_string(reply.to_string()).with_header(hdr));
                }
            }
        });

        let ingested: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
        let ingested_bg = ingested.clone();
        let mut st = BridgeState::new();
        st.ingestor = Some(Arc::new(ConversationIngestor::spawn_with_sink(
            Arc::new(move |path: &str, payload: &Value| {
                ingested_bg
                    .lock()
                    .unwrap()
                    .push((path.to_string(), payload.clone()));
                Ok(())
            }),
            st.ingest_telemetry.clone(),
        )));
        let state = Arc::new(st);

        let bridge = Server::http("127.0.0.1:0").unwrap();
        let bridge_url = format!("http://{}", bridge.server_addr().to_ip().unwrap());
        let policy = MemoryPolicy::new("all", 1024)
            .unwrap()
            .with_ingest_conversations(true);
        let conn = Config {
            schema: 1,
            endpoint: "https://127.0.0.1:1".into(),
            token_file: PathBuf::from("/nonexistent-token"),
            ca_file: None,
            client_identity: None,
            connect_address: None,
            thinclient_home: None,
            memory_root: PathBuf::from("/tmp"),
        };
        let backend = TestBackend {
            upstream: upstream_url,
            attached: Arc::new(AtomicBool::new(false)),
        };
        let state_srv = state.clone();
        std::thread::spawn(move || {
            let http = Client::new();
            for req in bridge.incoming_requests().take(4) {
                let _ = handle_bridge_request_with_state(
                    req,
                    &http,
                    &conn,
                    &policy,
                    &backend,
                    Some(&state_srv),
                );
            }
        });

        let client = Client::new();
        // 1. Non-streaming JSON turn -> ingested
        let r1 = client
            .post(format!("{bridge_url}/v1/chat/completions"))
            .header("X-Aimee-Session", "sess-json-1")
            .json(&json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Hello via JSON on 8001"}]
            }))
            .send()
            .unwrap();
        assert_eq!(r1.status(), 200);
        assert!(r1.text().unwrap().contains("JSON reply!"));

        // 2. Streaming SSE turn -> client gets raw SSE + ingested asynchronously
        let r2 = client
            .post(format!("{bridge_url}/v1/chat/completions"))
            .header("X-SmoothLLM-Session", "sess-sse-2")
            .json(&json!({
                "model": "qwen4-35b-a3b",
                "stream": true,
                "messages": [{"role": "user", "content": "Hello via SSE on 8001"}]
            }))
            .send()
            .unwrap();
        assert_eq!(r2.status(), 200);
        let sse_text = r2.text().unwrap();
        assert!(sse_text.contains("Streamed ") && sse_text.contains("reply!"));

        // 3. Explicit skip header -> NOT ingested
        let r3 = client
            .post(format!("{bridge_url}/v1/chat/completions"))
            .header("X-Aimee-Ingest", "off")
            .json(&json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Internal synthesis prompt"}]
            }))
            .send()
            .unwrap();
        assert_eq!(r3.status(), 200);

        // Wait for async worker to finish draining the 2 ingested turns (4 POSTs).
        for _ in 0..50 {
            if ingested.lock().unwrap().len() >= 4 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        // 4. Telemetry endpoint reports live conversation_ingest metrics.
        let tel: Value = client
            .get(format!("{bridge_url}/v1/native/telemetry"))
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(tel["ingest_conversations_enabled"], true);
        assert_eq!(tel["aimee_transport"], "https");
        assert_eq!(tel["conversation_ingest"]["turns_enqueued"], 2);
        assert_eq!(tel["conversation_ingest"]["transcripts_ok"], 2);
        assert_eq!(tel["conversation_ingest"]["memories_ok"], 2);
        assert_eq!(tel["conversation_ingest"]["skipped"], 1);

        let recorded = ingested.lock().unwrap();
        assert_eq!(recorded.len(), 4);
        assert_eq!(recorded[0].0, "/v1/sessions/record_transcript");
        assert_eq!(recorded[0].1["session_id"], "sess-json-1");
        assert_eq!(recorded[0].1["messages"][1]["type"], "assistant");
        assert_eq!(recorded[0].1["messages"][1]["sessionId"], "sess-json-1");
        assert_eq!(recorded[0].1["messages"][1]["message"]["content"], "JSON reply!");
        assert_eq!(recorded[2].0, "/v1/sessions/record_transcript");
        assert_eq!(recorded[2].1["session_id"], "sess-sse-2");
        assert_eq!(recorded[2].1["messages"][1]["type"], "assistant");
        assert_eq!(recorded[2].1["messages"][1]["sessionId"], "sess-sse-2");
        assert_eq!(recorded[2].1["messages"][1]["message"]["content"], "Streamed reply!");
    }
}
