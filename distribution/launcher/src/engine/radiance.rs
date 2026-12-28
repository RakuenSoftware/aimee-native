//! Radiance [`InferenceEngine`] implementation for Aimee Native.
//!
//! Fetches Aimee-authorized memory via the shared [`super::fetch_effective_memory`]
//! helper, prepares & warms named KV + Gated DeltaNet banks on Radiance via
//! `POST /v1/native/banks`, evicts LRU banks via `POST /v1/native/banks/delete`,
//! and forwards `/v1/chat/completions` with `native_bank_id` while keeping
//! memory outside the chat prompt.

use super::http_bridge::{BridgeBackend, serve_bridge};
use super::{
    InferenceEngine, MemoryPolicy, ModelBankLru, RadianceArgs, SmoothinferArgs,
    attach_ephemeral_slot2_tail, compute_static_bank_identity, format_dynamic_memory_text,
    format_static_bank_text, model_pins_qsa,
};
use sha2::{Digest, Sha256};
pub use super::{SUPPORTED_MODELS, compute_bank_identity, extract_task_hint, format_memory_text};
use crate::Config;
use crate::primitive::Primitive;
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct RadianceServeOptions {
    pub listen: String,
    pub radiance_url: String,
    pub default_model: Option<String>,
    pub limit_tokens: u32,
    pub store: String,
    pub native_tools: bool,
    pub native_budget_tokens: u32,
    pub ingest_conversations: bool,
}

/// Radiance backend implementing the shared [`InferenceEngine`] interface.
#[derive(Clone, Debug)]
pub struct RadianceEngine {
    pub options: RadianceServeOptions,
}

impl RadianceEngine {
    pub fn new(options: RadianceServeOptions) -> Self {
        Self { options }
    }

    pub fn from_args(args: RadianceArgs, fallback_model: Option<String>) -> Self {
        Self {
            options: RadianceServeOptions {
                listen: args.common.listen,
                radiance_url: args.radiance_url,
                default_model: args.common.model.or(fallback_model),
                limit_tokens: args.common.limit_tokens,
                store: args.common.store,
                native_tools: args.common.native_tools,
                native_budget_tokens: args.common.native_budget_tokens,
                ingest_conversations: super::resolve_ingest_conversations(args.common.ingest_conversations),
            },
        }
    }

    fn policy(&self) -> Result<MemoryPolicy> {
        Ok(MemoryPolicy::new(self.options.store.clone(), self.options.limit_tokens)?
            .with_native_tools(self.options.native_tools, self.options.native_budget_tokens)?
            .with_ingest_conversations(self.options.ingest_conversations))
    }
}

impl InferenceEngine for RadianceEngine {
    fn name(&self) -> &'static str {
        "radiance"
    }

    fn validate(&self) -> Result<()> {
        let _ = self.policy()?;
        ensure!(
            !self.options.listen.trim().is_empty(),
            "Radiance listen address must be non-empty"
        );
        ensure!(
            !self.options.radiance_url.trim().is_empty(),
            "Radiance upstream URL must be non-empty"
        );
        Ok(())
    }

    fn serve(&self, connection: Config) -> Result<()> {
        serve_radiance(connection, self.options.clone())
    }
}

/// Maximum number of warm native banks retained concurrently per model before
/// evicting the least-recently-used bank.
pub const MAX_WARM_BANKS_PER_MODEL: usize = 8;

/// How long a warm Radiance bank stays trusted without an extra
/// `GET /v1/native/banks` liveness probe on every turn.
pub const WARM_BANK_VERIFY_TTL: Duration = Duration::from_secs(15);

pub struct BankState {
    lru: ModelBankLru,
    verified_at: HashMap<(String, String), Instant>,
    bank_tokens: HashMap<(String, String), u64>,
    prepare_locks: HashMap<(String, String), Arc<Mutex<()>>>,
    verify_ttl: Duration,
}

impl Default for BankState {
    fn default() -> Self {
        Self::with_capacity(MAX_WARM_BANKS_PER_MODEL)
    }
}

impl BankState {
    pub fn with_capacity(max_warm_per_model: usize) -> Self {
        Self::with_capacity_and_ttl(max_warm_per_model, WARM_BANK_VERIFY_TTL)
    }

    pub fn with_capacity_and_ttl(max_warm_per_model: usize, verify_ttl: Duration) -> Self {
        Self {
            lru: ModelBankLru::with_capacity(max_warm_per_model),
            verified_at: HashMap::new(),
            bank_tokens: HashMap::new(),
            prepare_locks: HashMap::new(),
            verify_ttl,
        }
    }

    fn prepare_lock(&mut self, model: &str, bank_id: &str) -> Arc<Mutex<()>> {
        self.prepare_locks
            .entry((model.to_string(), bank_id.to_string()))
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    fn contains(&self, model: &str, bank_id: &str) -> bool {
        self.lru.contains(model, bank_id)
    }

    fn recently_verified(&self, model: &str, bank_id: &str) -> bool {
        if self.verify_ttl.is_zero() {
            return false;
        }
        self.verified_at
            .get(&(model.to_string(), bank_id.to_string()))
            .is_some_and(|ts| ts.elapsed() <= self.verify_ttl)
    }

    fn touch(&mut self, model: &str, bank_id: &str) {
        self.lru.touch(model, bank_id);
        self.verified_at
            .insert((model.to_string(), bank_id.to_string()), Instant::now());
    }

    fn set_tokens(&mut self, model: &str, bank_id: &str, tokens: u64) {
        if tokens > 0 {
            self.bank_tokens
                .insert((model.to_string(), bank_id.to_string()), tokens);
        }
    }

    pub(crate) fn tokens_for(&self, model: &str, bank_id: &str) -> u64 {
        self.tokens(model, bank_id)
    }

    fn tokens(&self, model: &str, bank_id: &str) -> u64 {
        self.bank_tokens
            .get(&(model.to_string(), bank_id.to_string()))
            .copied()
            .unwrap_or(0)
    }

    fn remove(&mut self, model: &str, bank_id: &str) {
        self.lru.remove(model, bank_id);
        self.verified_at
            .remove(&(model.to_string(), bank_id.to_string()));
        self.bank_tokens
            .remove(&(model.to_string(), bank_id.to_string()));
    }

    fn record_and_evict(&mut self, model: &str, bank_id: String, tokens: u64) -> Vec<String> {
        self.verified_at
            .insert((model.to_string(), bank_id.clone()), Instant::now());
        if tokens > 0 {
            self.bank_tokens
                .insert((model.to_string(), bank_id.clone()), tokens);
        }
        let evicted = self.lru.record_and_evict(model, bank_id);
        for old_id in &evicted {
            self.verified_at.remove(&(model.to_string(), old_id.clone()));
            self.bank_tokens.remove(&(model.to_string(), old_id.clone()));
            self.prepare_locks.remove(&(model.to_string(), old_id.clone()));
        }
        evicted
    }
}

struct BankPrepareSpec<'a> {
    bank_id: String,
    revision: String,
    text: String,
    slot: Option<u8>,
    parent_bank_id: Option<String>,
    log_label: &'a str,
}

fn ensure_bank_prepared(
    http: &Client,
    radiance_url: &str,
    state: &Mutex<BankState>,
    model: &str,
    spec: BankPrepareSpec<'_>,
) -> Result<String> {
    let BankPrepareSpec {
        bank_id,
        revision,
        text,
        slot,
        parent_bank_id,
        log_label,
    } = spec;
    let base = radiance_url.trim_end_matches('/');
    // Fast path: already warm and verified within TTL.
    let bank_lock = {
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains(model, &bank_id) && guard.recently_verified(model, &bank_id) {
            guard.lru.touch(model, &bank_id);
            return Ok(bank_id);
        }
        guard.prepare_lock(model, &bank_id)
    };
    // Singleflight per (model, bank_id): serialize concurrent cold-start/reverify
    // prepares so simultaneous turns never race to POST /v1/native/banks twice.
    let _singleflight = bank_lock.lock().unwrap_or_else(|e| e.into_inner());
    let (already_warm, fresh) = {
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        let warm = guard.contains(model, &bank_id);
        let fresh = warm && guard.recently_verified(model, &bank_id);
        if fresh {
            guard.lru.touch(model, &bank_id);
        }
        (warm, fresh)
    };
    if fresh {
        return Ok(bank_id);
    }
    if already_warm {
        let probed = http
            .get(format!("{base}/v1/native/banks"))
            .query(&[("model", model)])
            .send()
            .ok()
            .and_then(|r| r.json::<Value>().ok())
            .and_then(|v| {
                v.get("banks")?
                    .as_array()?
                    .iter()
                    .find(|b| b.get("id").and_then(|id| id.as_str()) == Some(bank_id.as_str()))
                    .map(|b| b.get("n_tokens").and_then(Value::as_u64).unwrap_or(0))
            });
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(toks) = probed {
            guard.touch(model, &bank_id);
            guard.set_tokens(model, &bank_id, toks);
            return Ok(bank_id);
        }
        guard.remove(model, &bank_id);
    }

    let pin_qsa = model_pins_qsa(model);
    let mut bank_payload = json!({
        "model": model,
        "id": bank_id,
        "revision": revision,
        "text": text,
        "pin_qsa": pin_qsa,
    });
    if let Some(s) = slot {
        bank_payload["slot"] = json!(s);
    }
    if let Some(ref pid) = parent_bank_id {
        bank_payload["parent_bank_id"] = json!(pid);
    }
    let resp = http
        .post(format!("{base}/v1/native/banks"))
        .json(&bank_payload)
        .send()
        .context("failed to reach Radiance /v1/native/banks")?;
    let status = resp.status();
    ensure!(
        status.is_success(),
        "Radiance /v1/native/banks failed: HTTP {}",
        status
    );
    let resp_json = resp.json::<Value>().ok();
    let format = resp_json
        .as_ref()
        .and_then(|v| v.get("format"))
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let n_tokens = resp_json
        .as_ref()
        .and_then(|v| v.get("n_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let recorded_tokens = if n_tokens > 0 {
        n_tokens
    } else {
        u64::from(crate::native_tools::estimate_tokens(&text))
    };
    eprintln!(
        "Aimee Native (Radiance): prepared {log_label} {bank_id} (model={model}, format={format}, tokens={n_tokens}, bytes={})",
        text.len()
    );

    let evicted = state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .record_and_evict(model, bank_id.clone(), recorded_tokens);
    for old_id in evicted {
        let _ = http
            .post(format!("{base}/v1/native/banks/delete"))
            .json(&json!({"model": model, "id": old_id}))
            .send();
    }
    Ok(bank_id)
}

/// Ensure Radiance has `bank_id` prepared for `model`, retaining up to
/// `max_warm_per_model` warm banks in LRU order before evicting the oldest bank.
pub fn sync_bank_with_radiance(
    http: &Client,
    radiance_url: &str,
    state: &Mutex<BankState>,
    model: &str,
    primitive: &Primitive,
) -> Result<Option<String>> {
    if primitive.is_empty() {
        return Ok(None);
    }
    let (bank_id, revision) = compute_bank_identity(model, primitive);
    // Prepare a single combined native bank (Slot 0 Persona + Slot 1 Native CLI
    // Tool Bank + Slot 2 Memory/Prefetch) so Radiance serves all three slots in
    // one KV bank without depending on unimplemented parent_bank_id chaining.
    let text = format_memory_text(primitive);
    let label = format!("bank (records={})", primitive.records.len());
    ensure_bank_prepared(
        http,
        radiance_url,
        state,
        model,
        BankPrepareSpec {
            bank_id,
            revision,
            text,
            slot: None,
            parent_bank_id: None,
            log_label: &label,
        },
    )
    .map(Some)
}

/// Prepare/reuse ONLY the static Slot 0 + Slot 1 bank (`compute_static_bank_identity`)
/// on Radiance so dynamic Slot 2 memory changes never churn `native_bank_id` or
/// bust the conversation's prefix KV/GDN cache.
pub fn sync_static_bank_with_radiance(
    http: &Client,
    radiance_url: &str,
    state: &Mutex<BankState>,
    model: &str,
    primitive: &Primitive,
) -> Result<Option<String>> {
    let Some((bank_id, revision)) = compute_static_bank_identity(model, primitive) else {
        return Ok(None);
    };
    let text = format_static_bank_text(primitive);
    if text.trim().is_empty() {
        return Ok(None);
    }
    ensure_bank_prepared(
        http,
        radiance_url,
        state,
        model,
        BankPrepareSpec {
            bank_id,
            revision,
            text,
            slot: None,
            parent_bank_id: None,
            log_label: "static slot0+1 bank",
        },
    )
    .map(Some)
}

struct RadianceBridgeBackend {
    opts: RadianceServeOptions,
    state: Mutex<BankState>,
}

impl BridgeBackend for RadianceBridgeBackend {
    fn display_name(&self) -> &str {
        "Radiance"
    }

    fn upstream_url(&self) -> &str {
        &self.opts.radiance_url
    }

    fn default_model(&self) -> Option<&str> {
        self.opts.default_model.as_deref()
    }

    fn attached_bank_tokens(&self, model: &str, body: &Value) -> u64 {
        let Some(bank_id) = body.get("native_bank_id").and_then(Value::as_str) else {
            return 0;
        };
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tokens(model, bank_id)
    }

    fn prepare_and_attach(
        &self,
        http: &Client,
        model: &str,
        primitive: &Primitive,
        body: &mut Value,
    ) -> Result<()> {
        if let Some(bank_id) = sync_static_bank_with_radiance(
            http,
            self.opts.radiance_url.trim_end_matches('/'),
            &self.state,
            model,
            primitive,
        )? && let Some(obj) = body.as_object_mut()
        {
            obj.insert("native_bank_id".to_string(), Value::String(bank_id));
        }
        attach_ephemeral_slot2_tail(body, primitive);
        Ok(())
    }
}

/// Serve an OpenAI-compatible HTTP bridge in front of Radiance backed by Aimee native memory.
pub fn serve_radiance(connection: Config, opts: RadianceServeOptions) -> Result<()> {
    let policy = MemoryPolicy::new(opts.store.clone(), opts.limit_tokens)?
        .with_native_tools(opts.native_tools, opts.native_budget_tokens)?
        .with_ingest_conversations(opts.ingest_conversations);
    let listen = opts.listen.clone();
    serve_bridge(
        &listen,
        connection,
        policy,
        RadianceBridgeBackend {
            opts,
            state: Mutex::new(BankState::default()),
        },
    )
}

#[derive(Clone, Debug)]
pub struct SmoothinferServeOptions {
    pub listen: String,
    pub smoothinfer_url: String,
    pub default_model: Option<String>,
    pub limit_tokens: u32,
    pub store: String,
    pub native_tools: bool,
    pub native_budget_tokens: u32,
    pub ingest_conversations: bool,
}

/// Smoothinfer heterogeneous engine backend implementing [`InferenceEngine`].
/// Speaks Smoothinfer's `/v1/native/banks`, `/v1/native/banks/delete`, and
/// `native_bank_id` protocol (Attention KV + GDN/GDP/PLE recurrent checkpoints).
#[derive(Clone, Debug)]
pub struct SmoothinferEngine {
    pub options: SmoothinferServeOptions,
}

impl SmoothinferEngine {
    pub fn new(options: SmoothinferServeOptions) -> Self {
        Self { options }
    }

    pub fn from_args(args: SmoothinferArgs, fallback_model: Option<String>) -> Self {
        Self {
            options: SmoothinferServeOptions {
                listen: args.common.listen,
                smoothinfer_url: args.smoothinfer_url,
                default_model: args.common.model.or(fallback_model),
                limit_tokens: args.common.limit_tokens,
                store: args.common.store,
                native_tools: args.common.native_tools,
                native_budget_tokens: args.common.native_budget_tokens,
                ingest_conversations: super::resolve_ingest_conversations(args.common.ingest_conversations),
            },
        }
    }

    fn policy(&self) -> Result<MemoryPolicy> {
        Ok(MemoryPolicy::new(self.options.store.clone(), self.options.limit_tokens)?
            .with_native_tools(self.options.native_tools, self.options.native_budget_tokens)?
            .with_ingest_conversations(self.options.ingest_conversations))
    }
}

impl InferenceEngine for SmoothinferEngine {
    fn name(&self) -> &'static str {
        "smoothinfer"
    }

    fn validate(&self) -> Result<()> {
        let _ = self.policy()?;
        ensure!(
            !self.options.listen.trim().is_empty(),
            "Smoothinfer listen address must be non-empty"
        );
        ensure!(
            !self.options.smoothinfer_url.trim().is_empty(),
            "Smoothinfer upstream URL must be non-empty"
        );
        Ok(())
    }

    fn serve(&self, connection: Config) -> Result<()> {
        serve_smoothinfer(connection, self.options.clone())
    }
}

/// Deterministic identity for an independent Slot 0 (persona instructions) bank.
pub fn compute_slot0_bank_identity(model: &str, instructions: &str) -> Option<(String, String)> {
    let trimmed = instructions.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut h = Sha256::new();
    h.update(b"slot0-v1\0");
    h.update(model.as_bytes());
    h.update(b"\0");
    h.update(trimmed.as_bytes());
    let digest = hex::encode(h.finalize());
    Some((format!("aimee-slot0-{}", &digest[..20]), digest))
}

/// Deterministic identity for an independent Slot 1 (Native CLI Tooling) bank
/// chained onto an optional Slot 0 `parent_bank_id`.
pub fn compute_slot1_bank_identity(
    model: &str,
    parent_bank_id: Option<&str>,
    tool_bank_digest: Option<&str>,
    tool_bank_text: &str,
) -> Option<(String, String)> {
    let trimmed = tool_bank_text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut h = Sha256::new();
    h.update(b"slot1-v1\0");
    h.update(model.as_bytes());
    h.update(b"\0");
    if let Some(pid) = parent_bank_id {
        h.update(pid.as_bytes());
    }
    h.update(b"\0");
    if let Some(d) = tool_bank_digest.map(str::trim).filter(|s| !s.is_empty()) {
        h.update(d.as_bytes());
    } else {
        h.update(trimmed.as_bytes());
    }
    let digest = hex::encode(h.finalize());
    Some((format!("aimee-slot1-{}", &digest[..20]), digest))
}

/// Prepare/reuse true independent chained Slot 0 (persona) and Slot 1 (native tools
/// via `parent_bank_id`) banks on Smoothinfer, returning `(slot0_id, slot1_id)`.
pub fn sync_three_slot_banks_with_smoothinfer(
    http: &Client,
    smoothinfer_url: &str,
    state: &Mutex<BankState>,
    model: &str,
    primitive: &Primitive,
) -> Result<(Option<String>, Option<String>)> {
    let slot0_id = if let Some(instr) = primitive.instructions.as_deref()
        && let Some((bank_id, revision)) = compute_slot0_bank_identity(model, instr)
    {
        Some(ensure_bank_prepared(
            http,
            smoothinfer_url,
            state,
            model,
            BankPrepareSpec {
                bank_id,
                revision,
                text: instr.trim().to_string(),
                slot: Some(0),
                parent_bank_id: None,
                log_label: "Smoothinfer slot0 (persona) bank",
            },
        )?)
    } else {
        None
    };

    let slot1_id = if let Some(tools) = primitive.tool_bank.as_deref()
        && let Some((bank_id, revision)) = compute_slot1_bank_identity(
            model,
            slot0_id.as_deref(),
            primitive.tool_bank_digest.as_deref(),
            tools,
        ) {
        let prepared = ensure_bank_prepared(
            http,
            smoothinfer_url,
            state,
            model,
            BankPrepareSpec {
                bank_id: bank_id.clone(),
                revision: revision.clone(),
                text: tools.trim().to_string(),
                slot: Some(1),
                parent_bank_id: slot0_id.clone(),
                log_label: "Smoothinfer slot1 (native tools) bank",
            },
        );
        match prepared {
            Ok(id) => Some(id),
            Err(err) if slot0_id.is_some() => {
                // If Slot 0 was evicted upstream within TTL, invalidate Slot 0 and re-chain once.
                if let Some(ref s0) = slot0_id {
                    state.lock().unwrap_or_else(|e| e.into_inner()).remove(model, s0);
                }
                let instr = primitive.instructions.as_deref().unwrap_or("");
                let (s0_id, s0_rev) =
                    compute_slot0_bank_identity(model, instr).ok_or(err)?;
                let rewarmed_s0 = ensure_bank_prepared(
                    http,
                    smoothinfer_url,
                    state,
                    model,
                    BankPrepareSpec {
                        bank_id: s0_id,
                        revision: s0_rev,
                        text: instr.trim().to_string(),
                        slot: Some(0),
                        parent_bank_id: None,
                        log_label: "Smoothinfer slot0 (persona) re-warm",
                    },
                )?;
                Some(ensure_bank_prepared(
                    http,
                    smoothinfer_url,
                    state,
                    model,
                    BankPrepareSpec {
                        bank_id,
                        revision,
                        text: tools.trim().to_string(),
                        slot: Some(1),
                        parent_bank_id: Some(rewarmed_s0),
                        log_label: "Smoothinfer slot1 (native tools) bank",
                    },
                )?)
            }
            Err(err) => return Err(err),
        }
    } else {
        None
    };

    Ok((slot0_id, slot1_id))
}

struct SmoothinferBridgeBackend {
    opts: SmoothinferServeOptions,
    state: Mutex<BankState>,
}

impl BridgeBackend for SmoothinferBridgeBackend {
    fn display_name(&self) -> &str {
        "Smoothinfer"
    }

    fn upstream_url(&self) -> &str {
        &self.opts.smoothinfer_url
    }

    fn default_model(&self) -> Option<&str> {
        self.opts.default_model.as_deref()
    }

    fn attached_bank_tokens(&self, model: &str, body: &Value) -> u64 {
        let Some(bank_id) = body.get("native_bank_id").and_then(Value::as_str) else {
            return 0;
        };
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tokens_for(model, bank_id)
    }

    fn prepare_and_attach(
        &self,
        http: &Client,
        model: &str,
        primitive: &Primitive,
        body: &mut Value,
    ) -> Result<()> {
        let (slot0_id, slot1_id) = sync_three_slot_banks_with_smoothinfer(
            http,
            self.opts.smoothinfer_url.trim_end_matches('/'),
            &self.state,
            model,
            primitive,
        )?;
        let slot2_memory = format_dynamic_memory_text(primitive);

        if let Some(obj) = body.as_object_mut() {
            if let Some(active_id) = slot1_id.as_ref().or(slot0_id.as_ref()) {
                obj.insert("native_bank_id".to_string(), Value::String(active_id.clone()));
            }
            if slot0_id.is_some() || slot1_id.is_some() || !slot2_memory.is_empty() {
                let mut slots_obj = serde_json::Map::new();
                if let Some(s0) = slot0_id {
                    slots_obj.insert("slot0_bank_id".to_string(), Value::String(s0));
                }
                if let Some(s1) = slot1_id {
                    slots_obj.insert("slot1_bank_id".to_string(), Value::String(s1));
                }
                if !slot2_memory.is_empty() {
                    // Deliver Slot 2 out-of-prompt directly to Smoothinfer's engine memory channel
                    // (leaving client `messages` 100% untouched while preserving KV + GDN checkpoints!).
                    slots_obj.insert("slot2_memory".to_string(), Value::String(slot2_memory));
                }
                obj.insert("native_slots".to_string(), Value::Object(slots_obj));
            }
        }
        Ok(())
    }
}

/// Serve an OpenAI-compatible HTTP bridge in front of Smoothinfer backed by Aimee native memory.
pub fn serve_smoothinfer(connection: Config, opts: SmoothinferServeOptions) -> Result<()> {
    let policy = MemoryPolicy::new(opts.store.clone(), opts.limit_tokens)?
        .with_native_tools(opts.native_tools, opts.native_budget_tokens)?
        .with_ingest_conversations(opts.ingest_conversations);
    let listen = opts.listen.clone();
    serve_bridge(
        &listen,
        connection,
        policy,
        SmoothinferBridgeBackend {
            opts,
            state: Mutex::new(BankState::default()),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::{SourceRecord, SourceVersion};
    use std::sync::Arc;
    use tiny_http::{Method, Response, Server};

    fn sample_primitive(rev: &str) -> Primitive {
        Primitive {
            schema: 1,
            instructions: None,
            tool_bank: None,
            tool_bank_digest: None,
            prefetch_hints: Vec::new(),
            prefetch_context: None,
            records: vec![SourceRecord {
                id: 7,
                content: "Project codename is ORION-7742.".into(),
                version: SourceVersion {
                    schema_version: 1,
                    owner_id: "00000000-0000-0000-0000-000000000001".into(),
                    record_id: "7".into(),
                    record_revision: rev.into(),
                },
            }],
        }
    }

    #[test]
    fn bank_identity_is_deterministic_and_changes_on_revision() {
        let p1 = sample_primitive("1");
        let p2 = sample_primitive("2");
        let (id1, r1) = compute_bank_identity("qwen4-unbound-iq6r", &p1);
        let (id1b, r1b) = compute_bank_identity("qwen4-unbound-iq6r", &p1);
        let (id2, r2) = compute_bank_identity("qwen4-unbound-iq6r", &p2);
        assert_eq!(id1, id1b);
        assert_eq!(r1, r1b);
        assert_ne!(id1, id2);
        assert_ne!(r1, r2);
        assert!(id1.starts_with("aimee-"));
    }

    #[test]
    fn extracts_task_hint_from_string_and_multimodal_user_messages() {
        let s = json!({"messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "What is my codename?"}]});
        assert_eq!(extract_task_hint(&s).as_deref(), Some("What is my codename?"));
        let a = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "Part A"}, {"type": "text", "text": "Part B"}]}]});
        assert_eq!(extract_task_hint(&a).as_deref(), Some("Part A\nPart B"));
    }

    #[test]
    fn extracts_task_hint_from_compacted_tool_loop_without_user_role() {
        let compacted = json!({
            "messages": [
                {"role": "system", "content": "[Prior conversation compacted] Wild Arms 2 retail parity"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c1"}]},
                {"role": "tool", "tool_call_id": "c1", "content": "exit_code: 0"}
            ]
        });
        assert_eq!(extract_task_hint(&compacted).as_deref(), Some("exit_code: 0"));
        let sys_only = json!({
            "messages": [
                {"role": "system", "content": "Goal: Wild Arms 2 retail parity"},
                {"role": "assistant", "content": null}
            ]
        });
        assert_eq!(
            extract_task_hint(&sys_only).as_deref(),
            Some("Goal: Wild Arms 2 retail parity")
        );
    }

    #[test]
    fn formats_memory_records_cleanly() {
        let txt = format_memory_text(&sample_primitive("1"));
        assert_eq!(txt, "- Project codename is ORION-7742.");
    }

    #[derive(Default)]
    struct MockRadianceState {
        banks: Vec<String>,
        prepares: Vec<String>,
        deletes: Vec<String>,
        list_gets: usize,
    }

    fn spawn_mock_radiance() -> (String, Arc<Mutex<MockRadianceState>>) {
        let server = Server::http("127.0.0.1:0").expect("bind mock radiance");
        let addr = server.server_addr().to_ip().expect("tcp addr");
        let url = format!("http://{addr}");
        let mock_state = Arc::new(Mutex::new(MockRadianceState::default()));
        let state_bg = mock_state.clone();
        std::thread::spawn(move || {
            for mut req in server.incoming_requests() {
                let path = req.url().to_string();
                let method = req.method().clone();
                if method == Method::Get && path.starts_with("/v1/native/banks") {
                    let mut st = state_bg.lock().unwrap();
                    st.list_gets += 1;
                    let list: Vec<Value> = st
                        .banks
                        .iter()
                        .map(|id| json!({"id": id}))
                        .collect();
                    let body = serde_json::to_vec(&json!({"banks": list})).unwrap();
                    let _ = req.respond(Response::from_data(body));
                } else if method == Method::Post && path == "/v1/native/banks" {
                    let mut raw = Vec::new();
                    let _ = req.as_reader().read_to_end(&mut raw);
                    let v: Value = serde_json::from_slice(&raw).unwrap();
                    let id = v["id"].as_str().unwrap().to_string();
                    let mut st = state_bg.lock().unwrap();
                    st.prepares.push(id.clone());
                    if !st.banks.contains(&id) {
                        st.banks.push(id);
                    }
                    let _ = req.respond(Response::from_string("{\"ok\":true}"));
                } else if method == Method::Post && path == "/v1/native/banks/delete" {
                    let mut raw = Vec::new();
                    let _ = req.as_reader().read_to_end(&mut raw);
                    let v: Value = serde_json::from_slice(&raw).unwrap();
                    let id = v["id"].as_str().unwrap().to_string();
                    let mut st = state_bg.lock().unwrap();
                    st.deletes.push(id.clone());
                    st.banks.retain(|b| b != &id);
                    let _ = req.respond(Response::from_string("{\"ok\":true}"));
                } else {
                    let _ = req.respond(Response::empty(404));
                }
            }
        });
        (url, mock_state)
    }

    #[test]
    fn alternating_banks_stay_warm_without_thrashing() {
        let (url, mock) = spawn_mock_radiance();
        let http = Client::new();
        let state = Mutex::new(BankState::with_capacity(4));
        let p1 = sample_primitive("1");
        let p2 = sample_primitive("2");

        let id1 = sync_bank_with_radiance(&http, &url, &state, "qwen4", &p1)
            .unwrap()
            .unwrap();
        let id2 = sync_bank_with_radiance(&http, &url, &state, "qwen4", &p2)
            .unwrap()
            .unwrap();
        assert_eq!(
            sync_bank_with_radiance(&http, &url, &state, "qwen4", &p1)
                .unwrap()
                .as_deref(),
            Some(id1.as_str())
        );
        assert_eq!(
            sync_bank_with_radiance(&http, &url, &state, "qwen4", &p2)
                .unwrap()
                .as_deref(),
            Some(id2.as_str())
        );

        let st = mock.lock().unwrap();
        assert_eq!(st.prepares, vec![id1.clone(), id2.clone()]);
        assert!(st.deletes.is_empty());
        assert_eq!(st.banks, vec![id1, id2]);
    }

    #[test]
    fn lru_evicts_least_recently_used_bank_when_capacity_exceeded() {
        let (url, mock) = spawn_mock_radiance();
        let http = Client::new();
        let state = Mutex::new(BankState::with_capacity(2));
        let p1 = sample_primitive("1");
        let p2 = sample_primitive("2");
        let p3 = sample_primitive("3");

        let id1 = sync_bank_with_radiance(&http, &url, &state, "qwen4", &p1)
            .unwrap()
            .unwrap();
        let id2 = sync_bank_with_radiance(&http, &url, &state, "qwen4", &p2)
            .unwrap()
            .unwrap();
        sync_bank_with_radiance(&http, &url, &state, "qwen4", &p1).unwrap();
        let id3 = sync_bank_with_radiance(&http, &url, &state, "qwen4", &p3)
            .unwrap()
            .unwrap();

        let st = mock.lock().unwrap();
        assert_eq!(st.deletes, vec![id2]);
        assert_eq!(st.banks, vec![id1, id3]);
    }

    #[test]
    fn empty_recall_does_not_evict_warm_banks() {
        let (url, mock) = spawn_mock_radiance();
        let http = Client::new();
        let state = Mutex::new(BankState::with_capacity(4));
        let p1 = sample_primitive("1");
        let empty = Primitive {
            schema: 1,
            instructions: None,
            tool_bank: None,
            tool_bank_digest: None,
            prefetch_hints: Vec::new(),
            prefetch_context: None,
            records: Vec::new(),
        };

        let id1 = sync_bank_with_radiance(&http, &url, &state, "qwen4", &p1)
            .unwrap()
            .unwrap();
        assert_eq!(
            sync_bank_with_radiance(&http, &url, &state, "qwen4", &empty).unwrap(),
            None
        );
        assert_eq!(
            sync_bank_with_radiance(&http, &url, &state, "qwen4", &p1)
                .unwrap()
                .as_deref(),
            Some(id1.as_str())
        );

        let st = mock.lock().unwrap();
        assert_eq!(st.prepares, vec![id1.clone()]);
        assert!(st.deletes.is_empty());
        assert_eq!(st.banks, vec![id1]);
    }

    #[test]
    fn instructions_lead_bank_text_and_change_bank_identity() {
        let mut p1 = sample_primitive("1");
        let (id_plain, _) = compute_bank_identity("qwen4", &p1);
        p1.instructions = Some("## Persona\nEngineer instructions".into());
        let (id_with_instr, _) = compute_bank_identity("qwen4", &p1);
        assert_ne!(id_plain, id_with_instr);
        let text = format_memory_text(&p1);
        assert!(text.starts_with("## Persona\nEngineer instructions\n- Project codename"));

        let (url, mock) = spawn_mock_radiance();
        let http = Client::new();
        let state = Mutex::new(BankState::with_capacity(4));
        let instr_only = Primitive {
            schema: 1,
            instructions: Some("## Persona\nEngineer".into()),
            tool_bank: None,
            tool_bank_digest: None,
            prefetch_hints: Vec::new(),
            prefetch_context: None,
            records: Vec::new(),
        };
        let id = sync_bank_with_radiance(&http, &url, &state, "qwen4", &instr_only)
            .unwrap()
            .unwrap();
        assert_eq!(mock.lock().unwrap().banks, vec![id]);
    }

    #[test]
    fn all_supported_models_maintain_isolated_warm_banks() {
        let (url, mock) = spawn_mock_radiance();
        let http = Client::new();
        let state = Mutex::new(BankState::with_capacity(2));
        let p = sample_primitive("1");
        let mut seen_ids = std::collections::HashSet::new();

        for model in SUPPORTED_MODELS {
            let id = sync_bank_with_radiance(&http, &url, &state, model, &p)
                .unwrap()
                .unwrap();
            assert!(seen_ids.insert(id.clone()), "bank ID collision for {model}");
            let id_again = sync_bank_with_radiance(&http, &url, &state, model, &p)
                .unwrap()
                .unwrap();
            assert_eq!(id, id_again);
        }

        let st = mock.lock().unwrap();
        assert_eq!(st.prepares.len(), SUPPORTED_MODELS.len());
        assert!(st.deletes.is_empty());
        assert_eq!(st.banks.len(), SUPPORTED_MODELS.len());
    }

    #[test]
    fn radiance_engine_validates_options_via_trait() {
        let valid = RadianceEngine::new(RadianceServeOptions {
            listen: "127.0.0.1:8001".into(),
            radiance_url: "http://127.0.0.1:8000".into(),
            default_model: Some("gemma4-12b".into()),
            limit_tokens: 4096,
            store: "all".into(),
            native_tools: true,
            native_budget_tokens: 16384,
            ingest_conversations: false,
        });
        assert_eq!(valid.name(), "radiance");
        assert!(valid.validate().is_ok());

        let invalid = RadianceEngine::new(RadianceServeOptions {
            listen: "".into(),
            radiance_url: "http://127.0.0.1:8000".into(),
            default_model: None,
            limit_tokens: 4096,
            store: "all".into(),
            native_tools: false,
            native_budget_tokens: 16384,
            ingest_conversations: false,
        });
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn three_slot_native_cli_bank_ordering_and_identity() {
        let mut p1 = sample_primitive("1");
        p1.instructions = Some("## Persona\nSystems engineer".into());
        p1.tool_bank = Some("# Aimee Native CLI Tool\n- index span <file> [R]".into());
        p1.tool_bank_digest = Some(format!("sha256:{}", "1".repeat(64)));

        let text = format_memory_text(&p1);
        let pos_persona = text.find("## Persona").unwrap();
        let pos_tools = text.find("# Aimee Native CLI Tool").unwrap();
        let pos_mem = text.find("ORION-7742").unwrap();
        assert!(pos_persona < pos_tools && pos_tools < pos_mem);

        let (id1, _) = compute_bank_identity("qwen4-35b-a3b", &p1);
        let mut p2 = p1.clone();
        p2.tool_bank_digest = Some(format!("sha256:{}", "2".repeat(64)));
        let (id2, _) = compute_bank_identity("qwen4-35b-a3b", &p2);
        assert_ne!(id1, id2);

        // Radiance sync must deliver all three slots in a single combined bank.
        let (url, mock) = spawn_mock_radiance();
        let http = Client::new();
        let state = Mutex::new(BankState::with_capacity(4));
        let synced_id = sync_bank_with_radiance(&http, &url, &state, "qwen4-35b-a3b", &p1)
            .unwrap()
            .unwrap();
        assert_eq!(synced_id, id1);
        let st = mock.lock().unwrap();
        assert_eq!(st.prepares.len(), 1);
        assert_eq!(st.banks, vec![id1]);
    }

    #[test]
    fn static_slot0_slot1_bank_stays_warm_while_slot2_attaches_ephemerally_at_tail() {
        let mut p1 = sample_primitive("1");
        p1.instructions = Some("<aimee-persona>Engineer</aimee-persona>".into());
        p1.tool_bank = Some("# Aimee Native CLI Tool\n- index find".into());
        p1.tool_bank_digest = Some("sha256:tools-v1".into());

        let mut p2 = sample_primitive("2");
        p2.instructions = p1.instructions.clone();
        p2.tool_bank = p1.tool_bank.clone();
        p2.tool_bank_digest = p1.tool_bank_digest.clone();
        p2.records[0].content = "Completely different turn-2 memory fact".into();

        // Static Slot 0+1 bank identity ignores Slot 2 record changes.
        let (sid1, _) = compute_static_bank_identity("qwen4-unbound-iq6r", &p1).unwrap();
        let (sid2, _) = compute_static_bank_identity("qwen4-unbound-iq6r", &p2).unwrap();
        assert_eq!(sid1, sid2);
        assert!(sid1.starts_with("aimee-static-"));

        // Radiance prepares the static Slot 0+1 bank only once across turns with different Slot 2.
        let (url, mock) = spawn_mock_radiance();
        let http = Client::new();
        let state = Mutex::new(BankState::with_capacity(4));
        let b1 = sync_static_bank_with_radiance(&http, &url, &state, "qwen4-unbound-iq6r", &p1)
            .unwrap()
            .unwrap();
        let b2 = sync_static_bank_with_radiance(&http, &url, &state, "qwen4-unbound-iq6r", &p2)
            .unwrap()
            .unwrap();
        assert_eq!(b1, sid1);
        assert_eq!(b2, sid1);
        assert_eq!(mock.lock().unwrap().prepares.len(), 1);

        // Ephemeral Slot 2 attaches at the tail of the current turn without mutating prior turns.
        let mut turn1 = json!({
            "model": "qwen4-unbound-iq6r",
            "messages": [
                {"role": "user", "content": "first question"}
            ]
        });
        attach_ephemeral_slot2_tail(&mut turn1, &p1);
        let t1_user = turn1["messages"][0]["content"].as_str().unwrap();
        assert!(t1_user.starts_with("first question"));
        assert!(t1_user.contains("<aimee-memory>"));
        assert!(t1_user.contains(p1.records[0].content.as_str()));

        let mut turn2 = json!({
            "model": "qwen4-unbound-iq6r",
            "messages": [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
                {"role": "user", "content": "second question"}
            ]
        });
        attach_ephemeral_slot2_tail(&mut turn2, &p2);
        assert_eq!(turn2["messages"][0]["content"], "first question");
        assert_eq!(turn2["messages"][1]["content"], "first answer");
        let t2_user = turn2["messages"][2]["content"].as_str().unwrap();
        assert!(t2_user.starts_with("second question"));
        assert!(t2_user.contains("Completely different turn-2 memory fact"));
        assert!(!t2_user.contains(p1.records[0].content.as_str()));
    }

    #[test]
    fn radiance_sync_supports_muse_glimmer_and_nemochonk_models() {
        assert!(SUPPORTED_MODELS.contains(&"muse-glimmer-1.5-30b"));
        assert!(SUPPORTED_MODELS.contains(&"nemochonk-nano-95b"));
        assert!(SUPPORTED_MODELS.contains(&"inkling-2-mini"));
        assert!(SUPPORTED_MODELS.contains(&"deepseek-v3"));
        assert!(SUPPORTED_MODELS.contains(&"deepseek-v3.2"));
        assert!(SUPPORTED_MODELS.contains(&"deepseek-v4-flash"));
        assert!(SUPPORTED_MODELS.contains(&"deepseek-v4-pro"));
        assert!(SUPPORTED_MODELS.contains(&"minimax-m3.1-flash"));
        assert!(SUPPORTED_MODELS.contains(&"minimax-m4"));
        assert!(SUPPORTED_MODELS.contains(&"glm-5.3-flash"));
        assert!(SUPPORTED_MODELS.contains(&"glm-5.4"));

        let (url, mock) = spawn_mock_radiance();
        let http = Client::new();
        let state = Mutex::new(BankState::default());
        let p = sample_primitive("1");

        let mut ids = Vec::new();
        for model in [
            "muse-glimmer-1.5-30b",
            "nemochonk-nano-95b",
            "inkling-2-mini",
            "deepseek-v3",
            "deepseek-v3.2",
            "deepseek-v4-flash",
            "deepseek-v4-pro",
            "minimax-m3.1-flash",
            "minimax-m4",
            "glm-5.3-flash",
            "glm-5.4",
        ] {
            let id = sync_bank_with_radiance(&http, &url, &state, model, &p)
                .unwrap()
                .unwrap();
            assert!(id.starts_with("aimee-"));
            let id_again = sync_bank_with_radiance(&http, &url, &state, model, &p)
                .unwrap()
                .unwrap();
            assert_eq!(id, id_again);
            ids.push(id);
        }
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                assert_ne!(ids[i], ids[j]);
            }
        }
        let prepares = &mock.lock().unwrap().prepares;
        assert_eq!(prepares.len(), 11);
        for (idx, id) in ids.iter().enumerate() {
            assert_eq!(&prepares[idx], id);
        }
    }

    #[test]
    fn warm_bank_skips_redundant_get_within_ttl_and_reprepares_after_expiry() {
        let (url, mock) = spawn_mock_radiance();
        let http = Client::new();
        let p = sample_primitive("1");

        // With default TTL, repeated warm turns skip GET /v1/native/banks completely.
        let state_ttl = Mutex::new(BankState::with_capacity_and_ttl(4, Duration::from_secs(30)));
        let id = sync_bank_with_radiance(&http, &url, &state_ttl, "qwen4-35b-a3b", &p)
            .unwrap()
            .unwrap();
        let id2 = sync_bank_with_radiance(&http, &url, &state_ttl, "qwen4-35b-a3b", &p)
            .unwrap()
            .unwrap();
        assert_eq!(id, id2);
        assert_eq!(mock.lock().unwrap().list_gets, 0);
        assert_eq!(mock.lock().unwrap().prepares.len(), 1);

        // With zero TTL (simulating expired liveness), a vanished bank on Radiance
        // is detected via GET and transparently re-prepared.
        let state_zero = Mutex::new(BankState::with_capacity_and_ttl(4, Duration::ZERO));
        sync_bank_with_radiance(&http, &url, &state_zero, "gemma4-12b", &p).unwrap();
        mock.lock().unwrap().banks.clear();
        sync_bank_with_radiance(&http, &url, &state_zero, "gemma4-12b", &p).unwrap();
        let st = mock.lock().unwrap();
        assert_eq!(st.list_gets, 1);
        assert_eq!(st.prepares.len(), 3);
    }

    #[test]
    fn smoothinfer_engine_validates_and_prepares_native_bank() {
        let valid = SmoothinferEngine::new(SmoothinferServeOptions {
            listen: "127.0.0.1:8001".into(),
            smoothinfer_url: "http://127.0.0.1:8080".into(),
            default_model: Some("qwen4-35b-a3b".into()),
            limit_tokens: 6144,
            store: "all".into(),
            native_tools: true,
            native_budget_tokens: 16384,
            ingest_conversations: true,
        });
        assert_eq!(valid.name(), "smoothinfer");
        assert!(valid.validate().is_ok());

        let invalid = SmoothinferEngine::new(SmoothinferServeOptions {
            listen: "127.0.0.1:8001".into(),
            smoothinfer_url: "  ".into(),
            default_model: None,
            limit_tokens: 6144,
            store: "all".into(),
            native_tools: false,
            native_budget_tokens: 16384,
            ingest_conversations: false,
        });
        assert!(invalid.validate().is_err());

        let (url, mock) = spawn_mock_radiance();
        let backend = SmoothinferBridgeBackend {
            opts: SmoothinferServeOptions {
                listen: "127.0.0.1:8001".into(),
                smoothinfer_url: url,
                default_model: Some("qwen4-35b-a3b".into()),
                limit_tokens: 6144,
                store: "all".into(),
                native_tools: true,
                native_budget_tokens: 16384,
                ingest_conversations: false,
            },
            state: Mutex::new(BankState::default()),
        };
        let mut prim = sample_primitive("1");
        prim.instructions = Some("<aimee-persona>Systems engineer</aimee-persona>".into());
        prim.tool_bank = Some("# Aimee Native CLI Tool\n- index find".into());
        prim.tool_bank_digest = Some("sha256:tools-v1".into());
        let mut body = json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Check status"}]
        });
        backend
            .prepare_and_attach(&Client::new(), "qwen4-35b-a3b", &prim, &mut body)
            .unwrap();
        let slots = body["native_slots"].as_object().expect("native_slots present");
        let s0 = slots["slot0_bank_id"].as_str().unwrap();
        let s1 = slots["slot1_bank_id"].as_str().unwrap();
        let s2 = slots["slot2_memory"].as_str().unwrap();
        assert!(s0.starts_with("aimee-slot0-"));
        assert!(s1.starts_with("aimee-slot1-"));
        assert_eq!(body["native_bank_id"].as_str(), Some(s1));
        assert!(s2.contains("ORION-7742"));
        // Client messages remain 100% untouched (Slot 2 is out-of-prompt!).
        assert_eq!(body["messages"][0]["content"].as_str(), Some("Check status"));
        assert_eq!(mock.lock().unwrap().prepares.len(), 2);
    }
}
