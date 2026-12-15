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
use super::llamacpp::{attach_bank_to_request, render_bank_prefix};
use super::{
    InferenceEngine, MemoryPolicy, PrefixCacheArgs, compute_bank_identity, format_memory_text,
};
use crate::Config;
use crate::primitive::Primitive;
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::collections::HashMap;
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
                listen: args.listen,
                upstream_url,
                default_model: args.model.or(fallback_model),
                limit_tokens: args.limit_tokens,
                store: args.store,
                warm_on_cold: !args.no_warm_on_cold,
            },
        }
    }
}

impl InferenceEngine for PrefixCacheEngine {
    fn name(&self) -> &'static str {
        self.options.profile.engine_name
    }

    fn validate(&self) -> Result<()> {
        let _ = MemoryPolicy::new(self.options.store.clone(), self.options.limit_tokens)?;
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
    attach_bank_to_request(body, bank_prefix, 0);
    if let Some(obj) = body.as_object_mut() {
        obj.remove("id_slot");
        obj.remove("cache_prompt");
    }
}

pub struct WarmPrefixState {
    warm_by_model: HashMap<String, Vec<String>>,
    max_warm_per_model: usize,
}

impl Default for WarmPrefixState {
    fn default() -> Self {
        Self::with_capacity(MAX_WARM_PREFIX_BANKS_PER_MODEL)
    }
}

impl WarmPrefixState {
    pub fn with_capacity(max_warm_per_model: usize) -> Self {
        Self {
            warm_by_model: HashMap::new(),
            max_warm_per_model: max_warm_per_model.max(1),
        }
    }

    fn contains(&self, model: &str, bank_id: &str) -> bool {
        self.warm_by_model
            .get(model)
            .is_some_and(|banks| banks.iter().any(|id| id == bank_id))
    }

    fn touch(&mut self, model: &str, bank_id: &str) {
        if let Some(banks) = self.warm_by_model.get_mut(model)
            && let Some(pos) = banks.iter().position(|id| id == bank_id)
        {
            let id = banks.remove(pos);
            banks.push(id);
        }
    }

    fn record(&mut self, model: &str, bank_id: String) {
        let banks = self.warm_by_model.entry(model.to_string()).or_default();
        banks.retain(|id| id != &bank_id);
        banks.push(bank_id);
        while banks.len() > self.max_warm_per_model {
            banks.remove(0);
        }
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
    let has_instructions = primitive
        .instructions
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    if primitive.records.is_empty() && !has_instructions {
        return Ok(None);
    }

    let (bank_id, _revision) = compute_bank_identity(model, primitive);
    let bank_prefix = render_bank_prefix(&format_memory_text(primitive));

    {
        let mut guard = state.lock().unwrap();
        if guard.contains(model, &bank_id) {
            guard.touch(model, &bank_id);
            return Ok(Some((bank_id, bank_prefix)));
        }
    }

    if warm_on_cold {
        let warm = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": model,
                "messages": [{"role": "system", "content": bank_prefix}],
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

    state.lock().unwrap().record(model, bank_id.clone());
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
        if let Some((_bank_id, bank_prefix)) = sync_prefix_bank(
            http,
            self.opts.upstream_url.trim_end_matches('/'),
            self.opts.profile.display_name,
            self.opts.warm_on_cold,
            &self.state,
            model,
            primitive,
        )? {
            attach_prefix_to_request(body, &bank_prefix);
        }
        Ok(())
    }
}

pub fn serve_prefix_cache(connection: Config, opts: PrefixCacheServeOptions) -> Result<()> {
    let policy = MemoryPolicy::new(opts.store.clone(), opts.limit_tokens)?;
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
    use crate::engine::http_bridge::handle_bridge_request;
    use crate::primitive::{SourceRecord, SourceVersion};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;
    use tiny_http::{Method, Response, Server};

    fn sample_primitive(rev: &str) -> Primitive {
        Primitive {
            schema: 1,
            instructions: Some("## Persona\nEngineer".into()),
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
                    listen: "127.0.0.1:8001".into(),
                    upstream_url: None,
                    model: None,
                    limit_tokens: 6144,
                    store: "all".into(),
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

    #[test]
    fn prefix_cache_http_bridge_proxies_models_and_fails_closed_on_authority_outage() {
        let (upstream_url, _warmed) = spawn_mock_prefix_server();
        let bridge = Server::http("127.0.0.1:0").unwrap();
        let addr = bridge.server_addr().to_ip().unwrap();
        let bridge_url = format!("http://{addr}");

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
        let backend = PrefixCacheBridgeBackend {
            opts: PrefixCacheServeOptions {
                profile: BASALT_PROFILE,
                listen: addr.to_string(),
                upstream_url,
                default_model: None,
                limit_tokens: 1024,
                store: "all".into(),
                warm_on_cold: true,
            },
            state: Mutex::new(WarmPrefixState::default()),
        };
        let policy = MemoryPolicy::new("all", 1024).unwrap();

        std::thread::spawn(move || {
            for req in bridge.incoming_requests().take(3) {
                let _ = handle_bridge_request(req, &http_bg, &conn, &policy, &backend);
            }
        });

        let client = Client::new();
        assert_eq!(client.get(format!("{bridge_url}/v1/models")).send().unwrap().status().as_u16(), 200);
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
        assert_eq!(
            client
                .post(format!("{bridge_url}/v1/chat/completions"))
                .json(&json!({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]}))
                .send()
                .unwrap()
                .status()
                .as_u16(),
            503
        );
    }
}
