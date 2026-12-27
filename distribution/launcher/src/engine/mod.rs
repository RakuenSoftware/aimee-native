//! Shared inference-engine interface and Aimee memory-selection helpers.
//!
//! All engine backends (vLLM, Radiance, and future engines) implement
//! [`InferenceEngine`] and share the same Aimee primitive fetch, baseline
//! fallback, task-hint extraction, and memory-policy validation logic.

pub mod http_bridge;
pub mod ingest;
pub mod llamacpp;
pub mod prefix_cache;
pub mod radiance;
pub mod sse_stream;
pub mod vllm;

use crate::Config;
use crate::primitive::{FetchRequest, Primitive, fetch_request, validate_store};
use anyhow::{Result, ensure};
use clap::{Args, Subcommand};
use reqwest::blocking::Client;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::PathBuf;

/// Per-model catalog metadata loaded at compile time from `distribution/models.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelCatalogEntry {
    pub id: &'static str,
    pub dialect: crate::native_tools::ModelToolDialect,
    pub pin_qsa: bool,
}

include!(concat!(env!("OUT_DIR"), "/model_catalog.rs"));

/// Look up canonical metadata for a model ID (case-insensitive).
pub fn lookup_model_catalog(model: &str) -> Option<&'static ModelCatalogEntry> {
    let trimmed = model.trim();
    MODEL_CATALOG
        .iter()
        .find(|entry| entry.id.eq_ignore_ascii_case(trimmed))
}

/// Returns whether Radiance should pin QSA attention weights for `model`.
pub fn model_pins_qsa(model: &str) -> bool {
    if let Some(entry) = lookup_model_catalog(model) {
        return entry.pin_qsa;
    }
    model.to_ascii_lowercase().contains("qwen4")
}

pub const MAX_TASK_HINT_BYTES: usize = 1024;
pub const MIN_MEMORY_TOKENS: u32 = 64;
pub const MAX_MEMORY_TOKENS: u32 = 8192;

/// Validated Aimee memory-fetch policy shared across all engines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPolicy {
    pub store: String,
    pub limit_tokens: u32,
    /// Enable Slot 1 Native CLI Tool Bank (`POST /v1/native/tools`) + hybrid loop.
    pub native_tools: bool,
    /// Configurable combined `aimee-native` ceiling across all native slots
    /// (default 16,384; separate from the LLM's own conversation context window).
    pub native_budget_tokens: u32,
    /// Asynchronously ingest completed `:8001` conversations into Aimee
    /// (`POST /v1/sessions/record_transcript` + `POST /v1/memory/store`).
    pub ingest_conversations: bool,
}

impl MemoryPolicy {
    pub fn new(store: impl Into<String>, limit_tokens: u32) -> Result<Self> {
        let policy = Self {
            store: store.into(),
            limit_tokens,
            native_tools: false,
            native_budget_tokens: crate::native_tools::DEFAULT_NATIVE_BUDGET_TOKENS,
            ingest_conversations: false,
        };
        policy.validate()?;
        Ok(policy)
    }

    pub fn with_native_tools(mut self, enabled: bool, native_budget_tokens: u32) -> Result<Self> {
        self.native_tools = enabled;
        self.native_budget_tokens = if native_budget_tokens == 0 {
            crate::native_tools::DEFAULT_NATIVE_BUDGET_TOKENS
        } else {
            native_budget_tokens
        };
        self.validate()?;
        Ok(self)
    }

    pub fn with_ingest_conversations(mut self, enabled: bool) -> Self {
        self.ingest_conversations = enabled;
        self
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (MIN_MEMORY_TOKENS..=MAX_MEMORY_TOKENS).contains(&self.limit_tokens),
            "limit_tokens must be between {} and {}",
            MIN_MEMORY_TOKENS,
            MAX_MEMORY_TOKENS
        );
        ensure!(
            self.native_budget_tokens >= 512,
            "native_budget_tokens must be >= 512"
        );
        validate_store(&self.store)?;
        Ok(())
    }
}

/// Per-request memory selection context extracted from an incoming chat/completion turn.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryContext<'a> {
    pub query: Option<&'a str>,
    pub persona: Option<&'a str>,
    pub role: Option<&'a str>,
    pub project: Option<&'a str>,
    pub workspace: Option<&'a str>,
    pub cwd: Option<&'a str>,
}

/// Common CLI flags shared by every OpenAI HTTP bridge engine
/// (Radiance, `llama.cpp`, SGLang, MLX, Strata, and Basalt).
#[derive(Clone, Debug, Args)]
pub struct CommonBridgeArgs {
    #[arg(long, default_value = "127.0.0.1:8001")]
    pub listen: String,
    #[arg(long)]
    pub model: Option<String>,
    #[arg(long, default_value_t = 6144)]
    pub limit_tokens: u32,
    /// Memory store scope requested from Aimee /v1/native/primitive: user, kb, or all.
    #[arg(long, default_value = "all")]
    pub store: String,
    /// Enable Slot 1 Native CLI Tool Bank (/v1/native/tools) + hybrid runtime_read loop.
    #[arg(long, default_value_t = false)]
    pub native_tools: bool,
    /// Combined aimee-native token ceiling across all native slots (default 16384).
    #[arg(long, default_value_t = 16384)]
    pub native_budget_tokens: u32,
    /// Asynchronously ingest completed conversations through this bridge into Aimee.
    #[arg(long, default_value_t = false)]
    pub ingest_conversations: bool,
}

/// Resolve conversation ingestion flag from CLI flag or `AIMEE_NATIVE_INGEST_CONVERSATIONS`.
pub fn resolve_ingest_conversations(cli_flag: bool) -> bool {
    if cli_flag {
        return true;
    }
    std::env::var("AIMEE_NATIVE_INGEST_CONVERSATIONS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

impl CommonBridgeArgs {
    pub fn policy(&self) -> Result<MemoryPolicy> {
        Ok(MemoryPolicy::new(self.store.clone(), self.limit_tokens)?
            .with_native_tools(self.native_tools, self.native_budget_tokens)?
            .with_ingest_conversations(resolve_ingest_conversations(self.ingest_conversations)))
    }

    pub fn validate_bridge(&self, upstream_url: &str, display_name: &str) -> Result<MemoryPolicy> {
        let policy = self.policy()?;
        ensure!(
            !self.listen.trim().is_empty(),
            "{display_name} listen address must be non-empty"
        );
        ensure!(
            !upstream_url.trim().is_empty(),
            "{display_name} upstream URL must be non-empty"
        );
        Ok(policy)
    }
}

/// Shared CLI arguments for launching the Radiance engine bridge.
#[derive(Clone, Debug, Args)]
pub struct RadianceArgs {
    #[command(flatten)]
    pub common: CommonBridgeArgs,
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    pub radiance_url: String,
}

/// Shared CLI arguments for launching the Smoothinfer heterogeneous engine bridge.
#[derive(Clone, Debug, Args)]
pub struct SmoothinferArgs {
    #[command(flatten)]
    pub common: CommonBridgeArgs,
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    pub smoothinfer_url: String,
}

/// Shared CLI arguments for launching the llama.cpp (`llama-server`) engine bridge.
#[derive(Clone, Debug, Args)]
pub struct LlamaCppArgs {
    #[command(flatten)]
    pub common: CommonBridgeArgs,
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    pub llamacpp_url: String,
    /// Dedicated llama-server slot index used to save/restore native banks.
    #[arg(long, default_value_t = 0)]
    pub slot_id: u32,
    /// Optional local directory matching `llama-server --slot-save-path` for LRU `.bin` cleanup.
    #[arg(long)]
    pub slot_save_dir: Option<PathBuf>,
}

/// Shared CLI arguments for automatic prefix-caching OpenAI engines
/// (SGLang, MLX, Strata, and Basalt).
#[derive(Clone, Debug, Args)]
pub struct PrefixCacheArgs {
    #[command(flatten)]
    pub common: CommonBridgeArgs,
    /// Upstream server URL (defaults to engine-specific default, e.g. :30000 for SGLang, :8080 for MLX/Strata/Basalt).
    #[arg(long)]
    pub upstream_url: Option<String>,
    /// Skip the 1-token cold prefix warm-up call and warm lazily on the first turn.
    #[arg(long, default_value_t = false)]
    pub no_warm_on_cold: bool,
}

/// Shared per-model LRU cache of warm/saved native bank IDs, ordered from
/// least-recently-used (front) to most-recently-used (back).
pub struct ModelBankLru {
    by_model: HashMap<String, Vec<String>>,
    max_per_model: usize,
}

impl ModelBankLru {
    pub fn with_capacity(max_per_model: usize) -> Self {
        Self {
            by_model: HashMap::new(),
            max_per_model: max_per_model.max(1),
        }
    }

    pub fn contains(&self, model: &str, bank_id: &str) -> bool {
        self.by_model
            .get(model)
            .is_some_and(|banks| banks.iter().any(|id| id == bank_id))
    }

    pub fn touch(&mut self, model: &str, bank_id: &str) {
        if let Some(banks) = self.by_model.get_mut(model)
            && let Some(pos) = banks.iter().position(|id| id == bank_id)
        {
            let id = banks.remove(pos);
            banks.push(id);
        }
    }

    pub fn remove(&mut self, model: &str, bank_id: &str) {
        if let Some(banks) = self.by_model.get_mut(model) {
            banks.retain(|id| id != bank_id);
        }
    }

    /// Record `bank_id` as most-recently-used for `model`, returning evicted LRU bank IDs.
    pub fn record_and_evict(&mut self, model: &str, bank_id: String) -> Vec<String> {
        let banks = self.by_model.entry(model.to_string()).or_default();
        banks.retain(|id| id != &bank_id);
        banks.push(bank_id);
        let mut evicted = Vec::new();
        while banks.len() > self.max_per_model {
            evicted.push(banks.remove(0));
        }
        evicted
    }
}

/// Shared CLI subcommands for all proxy-based inference engines, flattened into
/// both `aimee-native` (`main.rs`) and `aimee-model-client` (`model_client.rs`).
#[derive(Clone, Debug, Subcommand)]
pub enum ProxyEngineCommand {
    /// Serve an OpenAI-compatible native-memory bridge in front of a Radiance server.
    ServeRadiance(RadianceArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of a Smoothinfer server.
    ServeSmoothinfer(SmoothinferArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of a llama.cpp (`llama-server`) instance.
    ServeLlamacpp(LlamaCppArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of an SGLang server (RadixAttention).
    ServeSglang(PrefixCacheArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of an MLX (`mlx_lm.server`) instance.
    ServeMlx(PrefixCacheArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of a Strata server.
    ServeStrata(PrefixCacheArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of a Basalt server (Blackwell).
    ServeBasalt(PrefixCacheArgs),
}

impl ProxyEngineCommand {
    pub fn subcommand_name(&self) -> &'static str {
        match self {
            Self::ServeRadiance(_) => "serve-radiance",
            Self::ServeSmoothinfer(_) => "serve-smoothinfer",
            Self::ServeLlamacpp(_) => "serve-llamacpp",
            Self::ServeSglang(_) => "serve-sglang",
            Self::ServeMlx(_) => "serve-mlx",
            Self::ServeStrata(_) => "serve-strata",
            Self::ServeBasalt(_) => "serve-basalt",
        }
    }

    pub fn run(self, connection: Config, fallback_model: Option<String>) -> Result<()> {
        match self {
            Self::ServeRadiance(args) => {
                run(&radiance::RadianceEngine::from_args(args, fallback_model), connection)
            }
            Self::ServeSmoothinfer(args) => run(
                &radiance::SmoothinferEngine::from_args(args, fallback_model),
                connection,
            ),
            Self::ServeLlamacpp(args) => {
                run(&llamacpp::LlamaCppEngine::from_args(args, fallback_model), connection)
            }
            Self::ServeSglang(args) => run(
                &prefix_cache::PrefixCacheEngine::from_args(
                    prefix_cache::SGLANG_PROFILE,
                    args,
                    fallback_model,
                ),
                connection,
            ),
            Self::ServeMlx(args) => run(
                &prefix_cache::PrefixCacheEngine::from_args(
                    prefix_cache::MLX_PROFILE,
                    args,
                    fallback_model,
                ),
                connection,
            ),
            Self::ServeStrata(args) => run(
                &prefix_cache::PrefixCacheEngine::from_args(
                    prefix_cache::STRATA_PROFILE,
                    args,
                    fallback_model,
                ),
                connection,
            ),
            Self::ServeBasalt(args) => run(
                &prefix_cache::PrefixCacheEngine::from_args(
                    prefix_cache::BASALT_PROFILE,
                    args,
                    fallback_model,
                ),
                connection,
            ),
        }
    }
}

/// Shared CLI arguments for launching the vLLM engine.
#[derive(Clone, Debug, Args)]
pub struct VllmArgs {
    #[arg(long)]
    pub config: PathBuf,
    /// Memory store scope requested from Aimee /v1/native/primitive: user, kb, or all.
    #[arg(long)]
    pub store: Option<String>,
    /// Maximum memory tokens requested from Aimee /v1/native/primitive (64..=8192).
    #[arg(long)]
    pub limit_tokens: Option<u32>,
}

/// Standard interface implemented by every inference engine backend.
///
/// Adding a new inference engine requires implementing this trait in
/// `engine/<name>.rs` without duplicating Aimee authority checks, memory
/// selection, or client CLI plumbing.
pub trait InferenceEngine {
    /// Stable engine identifier (e.g. `"vllm"`, `"radiance"`).
    fn name(&self) -> &'static str;

    /// Validate engine options before opening credentials or binding sockets.
    fn validate(&self) -> Result<()>;

    /// Start serving requests against the enrolled Aimee connection.
    fn serve(&self, connection: Config) -> Result<()>;
}

/// Validate and run any [`InferenceEngine`] implementation.
pub fn run<E: InferenceEngine>(engine: &E, connection: Config) -> Result<()> {
    engine.validate()?;
    engine.serve(connection)
}

fn merge_baseline_primitive(query_prim: &mut Primitive, mut baseline: Primitive) -> Primitive {
    if baseline.instructions.is_none() {
        baseline.instructions = query_prim.instructions.take();
    }
    if baseline.prefetch_hints.is_empty() {
        baseline.prefetch_hints = std::mem::take(&mut query_prim.prefetch_hints);
    }
    baseline
}

/// Fetch Aimee-authorized native memory using the shared query + `session_start`
/// baseline fallback contract.
///
/// When `recipient` is `Some`, every request verifies the live thin-client
/// enrollment still matches the bound recipient identity.
pub fn fetch_effective_memory(
    http: &Client,
    connection: &Config,
    policy: &MemoryPolicy,
    ctx: &MemoryContext<'_>,
    recipient: Option<&str>,
) -> Result<Primitive> {
    policy.validate()?;
    let trimmed_query = ctx.query.map(str::trim).filter(|s| !s.is_empty());

    let mut primitive = if let Some(query) = trimmed_query {
        let mut req = FetchRequest::query(query, policy.limit_tokens, &policy.store);
        req.persona = ctx.persona;
        req.role = ctx.role;
        req.project = ctx.project;
        req.workspace = ctx.workspace;
        req.cwd = ctx.cwd;
        req.expected_recipient = recipient;
        fetch_request(http, connection, &req)?
    } else {
        Primitive {
            schema: 1,
            instructions: None,
            tool_bank: None,
            tool_bank_digest: None,
            prefetch_hints: Vec::new(),
            prefetch_context: None,
            records: Vec::new(),
        }
    };

    if primitive.records.is_empty() {
        let mut req = FetchRequest::baseline(policy.limit_tokens, &policy.store);
        req.persona = ctx.persona;
        req.role = ctx.role;
        req.project = ctx.project;
        req.workspace = ctx.workspace;
        req.cwd = ctx.cwd;
        req.expected_recipient = recipient;
        match fetch_request(http, connection, &req) {
            Ok(baseline)
                if !baseline.records.is_empty() || baseline.instructions.is_some() =>
            {
                primitive = merge_baseline_primitive(&mut primitive, baseline);
            }
            Ok(_) => {}
            Err(_) if trimmed_query.is_some() => {}
            Err(err) => return Err(err),
        }
    }

    Ok(primitive)
}

/// Build an ordered fact list placing prioritized persona/role instructions
/// first, followed by authorized memory records up to `max_items`.
pub fn format_memory_facts(primitive: &Primitive, max_items: usize) -> Vec<&str> {
    let mut facts = Vec::new();
    if max_items == 0 {
        return facts;
    }
    if let Some(instr) = primitive
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        facts.push(instr);
    }
    for rec in &primitive.records {
        if facts.len() >= max_items {
            break;
        }
        facts.push(rec.content.as_str());
    }
    facts
}

fn hash_static_prefix(hasher: &mut Sha256, model: &str, primitive: &Primitive) {
    hasher.update(model.as_bytes());
    hasher.update(b"\n");
    if let Some(instr) = primitive
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        hasher.update(b"instructions:");
        hasher.update(instr.as_bytes());
        hasher.update(b"\n");
    }
    if let Some(tdig) = primitive
        .tool_bank_digest
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        hasher.update(b"tools:");
        hasher.update(tdig.as_bytes());
        hasher.update(b"\n");
    } else if let Some(tb) = primitive
        .tool_bank
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        hasher.update(b"tools_text:");
        hasher.update(tb.as_bytes());
        hasher.update(b"\n");
    }
}

/// Deterministic bank ID and revision string from `(model, optional instructions, sorted record versions)`.
pub fn compute_bank_identity(model: &str, primitive: &Primitive) -> (String, String) {
    let mut keys: Vec<String> = primitive
        .records
        .iter()
        .map(|r| {
            format!(
                "{}:{}:{}",
                r.version.owner_id, r.version.record_id, r.version.record_revision
            )
        })
        .collect();
    keys.sort();
    let rev_joined = keys.join(",");
    let mut hasher = Sha256::new();
    hash_static_prefix(&mut hasher, model, primitive);
    hasher.update(rev_joined.as_bytes());
    let digest = hex::encode(hasher.finalize());
    (
        format!("aimee-{}", &digest[..24]),
        format!("sha256:{}", &digest[..16]),
    )
}

/// Deterministic identity for the static prefix bank (Slot 0 Persona + Slot 1
/// Native CLI Tool Bank), enabling Radiance/vLLM to keep Slots 0+1 warm across
/// turns while Slot 2 (Memory + Prefetch) updates dynamically.
pub fn compute_static_bank_identity(model: &str, primitive: &Primitive) -> Option<(String, String)> {
    let has_digest = primitive
        .tool_bank_digest
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    if !primitive.has_static_content() && !has_digest {
        return None;
    }
    let mut hasher = Sha256::new();
    hasher.update(b"static-v1\n");
    hash_static_prefix(&mut hasher, model, primitive);
    let digest = hex::encode(hasher.finalize());
    Some((
        format!("aimee-static-{}", &digest[..20]),
        format!("sha256:{}", &digest[..16]),
    ))
}

/// Canonical leading system-turn prefix shared by prefix-cache and slot-snapshot engines.
pub fn render_bank_prefix(memory_text: &str) -> String {
    format!("Authoritative memory:\n{memory_text}")
}

/// Prepend `bank_prefix` into the leading system message of an OpenAI chat
/// request body (merging into an existing string system message when present)
/// so prefix-caching and slot-based engines achieve 100% leading-prefix reuse.
pub fn prepend_system_prefix(body: &mut Value, bank_prefix: &str) {
    if let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) {
        let merge_existing = msgs
            .first()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("system")
            && msgs
                .first()
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .is_some();
        if merge_existing {
            if let Some(first) = msgs.first_mut()
                && let Some(existing) = first.get("content").and_then(Value::as_str)
            {
                let merged = if existing.trim().is_empty() {
                    bank_prefix.to_string()
                } else {
                    format!("{bank_prefix}\n\n{existing}")
                };
                first["content"] = Value::String(merged);
            }
        } else {
            msgs.insert(0, serde_json::json!({"role": "system", "content": bank_prefix}));
        }
    }
}

/// Render only the static prefix bank (Slot 0 Persona -> Slot 1 Native CLI Tool Bank).
pub fn format_static_bank_text(primitive: &Primitive) -> String {
    let mut out = String::new();
    if let Some(instr) = primitive
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push_str(instr);
    }
    if let Some(tb) = primitive
        .tool_bank
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(tb);
    }
    out
}

/// Render only the dynamic Slot-2 content (memory records + resolved prefetch context).
pub fn format_dynamic_memory_text(primitive: &Primitive) -> String {
    let mut out = String::new();
    for rec in &primitive.records {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("- ");
        out.push_str(rec.content.trim());
    }
    if let Some(pf) = primitive
        .prefetch_context
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(pf);
    }
    out
}

/// Render ordered 3-slot native prefix: Slot 0 (persona/role instructions),
/// Slot 1 (per-model Native CLI Tool Bank), and Slot 2 (bulleted Aimee memory
/// records + resolved prefetch context) into canonical text for native-bank prefill.
pub fn format_memory_text(primitive: &Primitive) -> String {
    let static_part = format_static_bank_text(primitive);
    let dynamic_part = format_dynamic_memory_text(primitive);
    match (static_part.is_empty(), dynamic_part.is_empty()) {
        (true, true) => String::new(),
        (false, true) => static_part,
        (true, false) => dynamic_part,
        (false, false) => format!("{static_part}\n{dynamic_part}"),
    }
}

/// Attach dynamic Slot 2 (recalled memories + prefetch context) as an ephemeral
/// tail block on the current in-flight request only.
///
/// Keeping Slot 0 + Slot 1 immutable at the front of the conversation and
/// placing Slot 2 at the tail right after the current user/tool turn ensures
/// that changing Slot 2 between turns never busts the cached prefix for
/// `[Slot 0+1 + Turns 1..N-1 + User N]`, and Slot 2 is never persisted into
/// future turns.
pub fn attach_ephemeral_slot2_tail(body: &mut Value, primitive: &Primitive) {
    let slot2 = format_dynamic_memory_text(primitive);
    if slot2.is_empty() {
        return;
    }
    let block = format!("<aimee-memory>\n{slot2}\n</aimee-memory>");
    if let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) {
        if let Some(last) = msgs.last_mut() {
            let role = last.get("role").and_then(Value::as_str).unwrap_or("");
            if role == "user" || role == "tool" {
                match last.get_mut("content") {
                    Some(Value::String(s)) => {
                        if !s.is_empty() {
                            s.push_str("\n\n");
                        }
                        s.push_str(&block);
                        return;
                    }
                    Some(Value::Array(parts)) => {
                        parts.push(serde_json::json!({"type": "text", "text": block}));
                        return;
                    }
                    _ => {}
                }
            }
        }
        msgs.push(serde_json::json!({"role": "user", "content": block}));
        return;
    }
    if let Some(prompt) = body.get("prompt").and_then(Value::as_str).map(str::to_string) {
        body["prompt"] = Value::String(if prompt.is_empty() {
            block
        } else {
            format!("{prompt}\n\n{block}")
        });
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn extract_message_text(msg: &Value) -> Option<String> {
    match msg.get("content") {
        Some(Value::String(s)) if !s.trim().is_empty() => {
            Some(truncate_utf8(s.trim(), MAX_TASK_HINT_BYTES))
        }
        Some(Value::Array(parts)) => {
            let mut acc = String::new();
            for part in parts {
                if part.get("type").and_then(|v| v.as_str()) == Some("text")
                    && let Some(t) = part.get("text").and_then(|v| v.as_str())
                {
                    if !acc.is_empty() {
                        acc.push('\n');
                    }
                    acc.push_str(t);
                }
            }
            if !acc.trim().is_empty() {
                Some(truncate_utf8(acc.trim(), MAX_TASK_HINT_BYTES))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Extract a bounded `task_hint` from an OpenAI chat/completion request body.
///
/// Prefers the latest non-empty `user` message; falls back to `assistant`,
/// `tool`, or `system` for compacted tool-use loops, and finally `prompt`.
pub fn extract_task_hint(body: &Value) -> Option<String> {
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for msg in msgs.iter().rev() {
            if msg.get("role").and_then(|v| v.as_str()) == Some("user")
                && let Some(hint) = extract_message_text(msg)
            {
                return Some(hint);
            }
        }
        for fallback_role in ["assistant", "tool", "system"] {
            for msg in msgs.iter().rev() {
                if msg.get("role").and_then(|v| v.as_str()) == Some(fallback_role)
                    && let Some(hint) = extract_message_text(msg)
                {
                    return Some(hint);
                }
            }
        }
    }
    body.get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| truncate_utf8(s, MAX_TASK_HINT_BYTES))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct DummyEngine {
        valid: bool,
        served: AtomicBool,
    }

    impl InferenceEngine for DummyEngine {
        fn name(&self) -> &'static str {
            "dummy"
        }
        fn validate(&self) -> Result<()> {
            ensure!(self.valid, "invalid dummy engine");
            Ok(())
        }
        fn serve(&self, _connection: Config) -> Result<()> {
            self.served.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    fn dummy_config() -> Config {
        Config {
            schema: 1,
            endpoint: "https://example.invalid:8743".into(),
            token_file: PathBuf::from("/tmp/unused"),
            memory_root: PathBuf::from("/tmp/unused-mem"),
            ca_file: None,
            client_identity: None,
            connect_address: None,
            thinclient_home: None,
        }
    }

    #[test]
    fn engine_run_validates_before_serving() {
        let bad = DummyEngine {
            valid: false,
            served: AtomicBool::new(false),
        };
        assert!(run(&bad, dummy_config()).is_err());
        assert!(!bad.served.load(Ordering::SeqCst));

        let good = DummyEngine {
            valid: true,
            served: AtomicBool::new(false),
        };
        assert_eq!(good.name(), "dummy");
        run(&good, dummy_config()).unwrap();
        assert!(good.served.load(Ordering::SeqCst));
    }

    #[test]
    fn memory_policy_enforces_store_and_token_bounds() {
        assert!(MemoryPolicy::new("all", 1024).is_ok());
        assert!(MemoryPolicy::new("user", 64).is_ok());
        assert!(MemoryPolicy::new("kb", 8192).is_ok());
        assert!(MemoryPolicy::new("invalid", 1024).is_err());
        assert!(MemoryPolicy::new("all", 32).is_err());
        assert!(MemoryPolicy::new("all", 16384).is_err());
    }

    #[test]
    fn merge_baseline_primitive_preserves_query_prefetch_hints_and_instructions() {
        let mut query_prim = Primitive {
            schema: 1,
            instructions: Some("slot0-query".into()),
            tool_bank: None,
            tool_bank_digest: None,
            prefetch_hints: vec![crate::primitive::PrefetchHint {
                kind: "path".into(),
                value: "src/server/server_http.c".into(),
            }],
            prefetch_context: None,
            records: Vec::new(),
        };
        let baseline = Primitive {
            schema: 1,
            instructions: None,
            tool_bank: None,
            tool_bank_digest: None,
            prefetch_hints: Vec::new(),
            prefetch_context: None,
            records: vec![crate::primitive::SourceRecord {
                id: 1,
                version: crate::primitive::SourceVersion {
                    schema_version: 1,
                    owner_id: "o1".into(),
                    record_id: "r1".into(),
                    record_revision: "1".into(),
                },
                content: "remember this".into(),
            }],
        };
        let merged = merge_baseline_primitive(&mut query_prim, baseline);
        assert_eq!(merged.records.len(), 1);
        assert_eq!(merged.instructions.as_deref(), Some("slot0-query"));
        assert_eq!(merged.prefetch_hints.len(), 1);
        assert_eq!(merged.prefetch_hints[0].kind, "path");
        assert_eq!(merged.prefetch_hints[0].value, "src/server/server_http.c");
    }

    #[test]
    fn all_proxy_engine_subcommands_accept_native_tools_and_budget_flags() {
        use clap::Parser;

        #[derive(Parser)]
        struct TestCli {
            #[command(subcommand)]
            cmd: ProxyEngineCommand,
        }

        for subcmd in [
            "serve-radiance",
            "serve-smoothinfer",
            "serve-llamacpp",
            "serve-sglang",
            "serve-mlx",
            "serve-strata",
            "serve-basalt",
        ] {
            let parsed = TestCli::try_parse_from([
                "aimee-native",
                subcmd,
                "--native-tools",
                "--native-budget-tokens",
                "24576",
                "--limit-tokens",
                "4096",
                "--store",
                "all",
            ])
            .unwrap_or_else(|e| panic!("failed to parse {subcmd}: {e}"));
            assert_eq!(parsed.cmd.subcommand_name(), subcmd);
        }
    }
}
