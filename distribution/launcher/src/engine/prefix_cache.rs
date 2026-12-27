//! Shared [`InferenceEngine`] implementation for automatic prefix-caching
//! OpenAI-compatible inference servers: **SGLang**, **MLX (`mlx_lm.server`)**,
//! **Strata**, and **Basalt**.
//!
//! All four engines automatically cache and reuse immutable leading prompt
//! prefixes (RadixAttention in SGLang, unified-memory prompt cache in MLX,
//! disk/memory prefix cache in Strata, slot checkpoint cache in Basalt).
//! Rather than duplicating HTTP bridge code four times, each engine is a small
//! declarative [`PrefixCacheProfile`] composed on top of [`PrefixCacheEngine`].

use super::http_bridge::{BridgeBackend, serve_bridge};
use super::{
    InferenceEngine, MemoryPolicy, ModelBankLru, PrefixCacheArgs, attach_ephemeral_slot2_tail,
    compute_bank_identity, format_memory_text, prepend_system_prefix, render_bank_prefix,
};
use crate::Config;
use crate::primitive::Primitive;
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::sync::Mutex;

/// Maximum number of warmed prefix bank IDs tracked per model in LRU order.
pub const MAX_WARM_PREFIX_BANKS_PER_MODEL: usize = 8;

/// Declarative backend profile for an automatic prefix-caching OpenAI server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixCacheProfile {
    pub engine_name: &'static str,
    pub display_name: &'static str,
    pub default_upstream_url: &'static str,
}

pub const SGLANG_PROFILE: PrefixCacheProfile = PrefixCacheProfile {
    engine_name: "sglang",
    display_name: "SGLang",
    default_upstream_url: "http://127.0.0.1:30000",
};

pub const MLX_PROFILE: PrefixCacheProfile = PrefixCacheProfile {
    engine_name: "mlx",
    display_name: "MLX",
    default_upstream_url: "http://127.0.0.1:8080",
};

pub const STRATA_PROFILE: PrefixCacheProfile = PrefixCacheProfile {
    engine_name: "strata",
    display_name: "Strata",
    default_upstream_url: "http://127.0.0.1:8080",
};

pub const BASALT_PROFILE: PrefixCacheProfile = PrefixCacheProfile {
    engine_name: "basalt",
    display_name: "Basalt",
    default_upstream_url: "http://127.0.0.1:8080",
};

#[derive(Clone, Debug)]
pub struct PrefixCacheServeOptions {
    pub profile: PrefixCacheProfile,
    pub listen: String,
    pub upstream_url: String,
    pub default_model: Option<String>,
    pub limit_tokens: u32,
    pub store: String,
    pub warm_on_cold: bool,
    pub native_tools: bool,
    pub native_budget_tokens: u32,
    pub ingest_conversations: bool,
}

/// Composable [`InferenceEngine`] for SGLang, MLX, Strata, and Basalt.
#[derive(Clone, Debug)]
pub struct PrefixCacheEngine {
    pub options: PrefixCacheServeOptions,
}

impl PrefixCacheEngine {
    pub fn new(options: PrefixCacheServeOptions) -> Self {
        Self { options }
    }

    pub fn from_args(
        profile: PrefixCacheProfile,
        args: PrefixCacheArgs,
        fallback_model: Option<String>,
    ) -> Self {
        let upstream_url = args
            .upstream_url
            .unwrap_or_else(|| profile.default_upstream_url.to_string());
        Self {
            options: PrefixCacheServeOptions {
                profile,
                listen: args.common.listen,
                upstream_url,
                default_model: args.common.model.or(fallback_model),
                limit_tokens: args.common.limit_tokens,
                store: args.common.store,
                warm_on_cold: !args.no_warm_on_cold,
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

impl InferenceEngine for PrefixCacheEngine {
    fn name(&self) -> &'static str {
        self.options.profile.engine_name
    }

    fn validate(&self) -> Result<()> {
        let _ = self.policy()?;
        ensure!(
            !self.options.listen.trim().is_empty(),
            "{} listen address must be non-empty",
            self.options.profile.display_name
        );
        ensure!(
            !self.options.upstream_url.trim().is_empty(),
            "{} upstream URL must be non-empty",
            self.options.profile.display_name
        );
        Ok(())
    }

    fn serve(&self, connection: Config) -> Result<()> {
        serve_prefix_cache(connection, self.options.clone())
    }
}

/// Attach the immutable canonical bank prefix at the very front of `messages`
/// without `llama.cpp`-specific `id_slot`/`cache_prompt` fields so automatic
/// prefix caches (RadixAttention, MLX prompt cache, Strata/Basalt prefix cache)
/// achieve 100% prefix match across turns.
pub fn attach_prefix_to_request(body: &mut Value, bank_prefix: &str) {
    prepend_system_prefix(body, bank_prefix);
}

pub struct WarmPrefixState(ModelBankLru);

impl Default for WarmPrefixState {
    fn default() -> Self {
        Self::with_capacity(MAX_WARM_PREFIX_BANKS_PER_MODEL)
    }
}

impl WarmPrefixState {
    pub fn with_capacity(max_warm_per_model: usize) -> Self {
        Self(ModelBankLru::with_capacity(max_warm_per_model))
    }

    fn contains(&self, model: &str, bank_id: &str) -> bool {
        self.0.contains(model, bank_id)
    }

    fn touch(&mut self, model: &str, bank_id: &str) {
        self.0.touch(model, bank_id);
    }

    fn record(&mut self, model: &str, bank_id: String) {
        let _ = self.0.record_and_evict(model, bank_id);
    }
}

/// Prepare/warm the canonical bank prefix in the upstream engine's automatic
/// prefix cache (when `warm_on_cold` is enabled and the bank is cold).
pub fn sync_prefix_bank(
    http: &Client,
    upstream_url: &str,
    display_name: &str,
    warm_on_cold: bool,
    state: &Mutex<WarmPrefixState>,
    model: &str,
    primitive: &Primitive,
) -> Result<Option<(String, String)>> {
    let base = upstream_url.trim_end_matches('/');
    if primitive.is_empty() {
        return Ok(None);
    }

    let (bank_id, _revision) = compute_bank_identity(model, primitive);
    let bank_prefix = render_bank_prefix(&format_memory_text(primitive));

    {
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains(model, &bank_id) {
            guard.touch(model, &bank_id);
            return Ok(Some((bank_id, bank_prefix)));
        }
    }

    if warm_on_cold {
        // Include a minimal trailing user message so strict Jinja chat templates
        // (for example Qwen3.8-27B and Mistral/NemoChonk) accept the warm prefill.
        let warm = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": model,
                "messages": [
                    {"role": "system", "content": bank_prefix},
                    {"role": "user", "content": "."}
                ],
                "max_tokens": 1,
                "temperature": 0,
            }))
            .send()
            .with_context(|| format!("failed to warm {display_name} prefix cache"))?;
        ensure!(
            warm.status().is_success(),
            "{display_name} prefix warm failed: HTTP {}",
            warm.status()
        );
        eprintln!(
            "Aimee Native ({display_name}): warmed prefix bank {bank_id} (model={model}, records={}, bytes={})",
            primitive.records.len(),
            bank_prefix.len()
        );
    }

    state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .record(model, bank_id.clone());
    Ok(Some((bank_id, bank_prefix)))
}

struct PrefixCacheBridgeBackend {
    opts: PrefixCacheServeOptions,
    state: Mutex<WarmPrefixState>,
}

impl BridgeBackend for PrefixCacheBridgeBackend {
    fn display_name(&self) -> &str {
        self.opts.profile.display_name
    }

    fn upstream_url(&self) -> &str {
        &self.opts.upstream_url
    }

    fn default_model(&self) -> Option<&str> {
        self.opts.default_model.as_deref()
    }

    fn prepare_and_attach(
        &self,
        http: &Client,
        model: &str,
        primitive: &Primitive,
        body: &mut Value,
    ) -> Result<()> {
        let static_only = primitive.static_only();
        if let Some((_bank_id, bank_prefix)) = sync_prefix_bank(
            http,
            self.opts.upstream_url.trim_end_matches('/'),
            self.opts.profile.display_name,
            self.opts.warm_on_cold,
            &self.state,
            model,
            &static_only,
        )? {
            attach_prefix_to_request(body, &bank_prefix);
        }
        attach_ephemeral_slot2_tail(body, primitive);
        Ok(())
    }
}

pub fn serve_prefix_cache(connection: Config, opts: PrefixCacheServeOptions) -> Result<()> {
    let policy = MemoryPolicy::new(opts.store.clone(), opts.limit_tokens)?
        .with_native_tools(opts.native_tools, opts.native_budget_tokens)?
        .with_ingest_conversations(opts.ingest_conversations);
    let listen = opts.listen.clone();
    serve_bridge(
        &listen,
        connection,
        policy,
        PrefixCacheBridgeBackend {
            opts,
            state: Mutex::new(WarmPrefixState::default()),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::SUPPORTED_MODELS;
    use crate::primitive::{SourceRecord, SourceVersion};
    use std::sync::Arc;
    use tiny_http::{Method, Response, Server};

    fn sample_primitive(rev: &str) -> Primitive {
        Primitive {
            schema: 1,
            instructions: Some("## Persona\nEngineer".into()),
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

    fn spawn_mock_prefix_server() -> (String, Arc<Mutex<Vec<String>>>) {
        let server = Server::http("127.0.0.1:0").expect("bind mock prefix server");
        let addr = server.server_addr().to_ip().expect("ip");
        let url = format!("http://{addr}");
        let warmed = Arc::new(Mutex::new(Vec::new()));
        let bg = warmed.clone();
        std::thread::spawn(move || {
            for mut req in server.incoming_requests() {
                if *req.method() == Method::Get && req.url() == "/v1/models" {
                    let _ = req.respond(Response::from_string(r#"{"data":[{"id":"qwen4"}]}"#));
                } else if *req.method() == Method::Post && req.url() == "/v1/chat/completions" {
                    let mut raw = Vec::new();
                    let _ = req.as_reader().read_to_end(&mut raw);
                    let v: Value = serde_json::from_slice(&raw).unwrap();
                    let has_user = v["messages"]
                        .as_array()
                        .is_some_and(|msgs| msgs.iter().any(|m| m["role"] == "user"));
                    if !has_user {
                        let _ = req.respond(
                            Response::from_string(
                                r#"{"error":{"code":500,"message":"Jinja Exception: No user query found in messages."}}"#,
                            )
                            .with_status_code(500),
                        );
                        continue;
                    }
                    bg.lock()
                        .unwrap()
                        .push(v["model"].as_str().unwrap_or("").to_string());
                    let _ = req.respond(Response::from_string(
                        r#"{"choices":[{"message":{"role":"assistant","content":"ok"}}]}"#,
                    ));
                } else {
                    let _ = req.respond(Response::empty(404));
                }
            }
        });
        (url, warmed)
    }

    #[test]
    fn all_four_profiles_validate_and_default_upstream_urls_correctly() {
        for (profile, expected_name, expected_url) in [
            (SGLANG_PROFILE, "sglang", "http://127.0.0.1:30000"),
            (MLX_PROFILE, "mlx", "http://127.0.0.1:8080"),
            (STRATA_PROFILE, "strata", "http://127.0.0.1:8080"),
            (BASALT_PROFILE, "basalt", "http://127.0.0.1:8080"),
        ] {
            let engine = PrefixCacheEngine::from_args(
                profile,
                PrefixCacheArgs {
                    common: crate::engine::CommonBridgeArgs {
                        listen: "127.0.0.1:8001".into(),
                        model: None,
                        limit_tokens: 6144,
                        store: "all".into(),
                        native_tools: true,
                        native_budget_tokens: 16384,
                        ingest_conversations: false,
                    },
                    upstream_url: None,
                    no_warm_on_cold: false,
                },
                Some("qwen4-35b-a3b".into()),
            );
            assert_eq!(engine.name(), expected_name);
            assert_eq!(engine.options.upstream_url, expected_url);
            assert_eq!(engine.options.default_model.as_deref(), Some("qwen4-35b-a3b"));
            assert!(engine.validate().is_ok());
        }
    }

    #[test]
    fn prefix_cache_warms_once_per_bank_across_all_six_models_and_strips_llamacpp_fields() {
        let (url, warmed) = spawn_mock_prefix_server();
        let http = Client::new();
        let state = Mutex::new(WarmPrefixState::with_capacity(4));
        let p = sample_primitive("1");

        for model in SUPPORTED_MODELS {
            let (id1, _) = sync_prefix_bank(&http, &url, "SGLang", true, &state, model, &p)
                .unwrap()
                .unwrap();
            let (id2, _) = sync_prefix_bank(&http, &url, "SGLang", true, &state, model, &p)
                .unwrap()
                .unwrap();
            assert_eq!(id1, id2);
        }
        assert_eq!(warmed.lock().unwrap().len(), SUPPORTED_MODELS.len());

        let mut req = json!({"messages": [{"role": "user", "content": "hi"}]});
        attach_prefix_to_request(&mut req, "Authoritative memory:\n- Fact");
        assert!(req.get("id_slot").is_none());
        assert!(req.get("cache_prompt").is_none());
        assert_eq!(req["messages"][0]["role"], "system");
    }
}
