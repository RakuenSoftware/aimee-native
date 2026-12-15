//! `llama.cpp` (`llama-server`) [`InferenceEngine`] implementation for Aimee Native.
//!
//! Works with unmodified `llama-server --slot-save-path <dir>` across CUDA,
//! ROCm, Vulkan, Apple Silicon Metal, and CPU. Fetches Aimee-authorized memory
//! via the shared [`super::fetch_effective_memory`] helper, snapshots warmed
//! KV + recurrent slot states to `<bank_id>.bin` via `POST /slots/{id}?action=save`,
//! restores warm banks via `POST /slots/{id}?action=restore`, and forwards
//! `/v1/chat/completions` with `id_slot` + `cache_prompt: true`.

use super::http_bridge::{BridgeBackend, serve_bridge};
use super::{
    InferenceEngine, LlamaCppArgs, MemoryPolicy, compute_bank_identity, format_memory_text,
};
use crate::Config;
use crate::primitive::Primitive;
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Maximum number of saved `.bin` native-bank snapshots retained per model before LRU eviction.
pub const MAX_SAVED_BANKS_PER_MODEL: usize = 8;

#[derive(Clone, Debug)]
pub struct LlamaCppServeOptions {
    pub listen: String,
    pub llamacpp_url: String,
    pub default_model: Option<String>,
    pub slot_id: u32,
    pub slot_save_dir: Option<PathBuf>,
    pub limit_tokens: u32,
    pub store: String,
}

/// `llama.cpp` (`llama-server`) backend implementing the shared [`InferenceEngine`] interface.
#[derive(Clone, Debug)]
pub struct LlamaCppEngine {
    pub options: LlamaCppServeOptions,
}

impl LlamaCppEngine {
    pub fn new(options: LlamaCppServeOptions) -> Self {
        Self { options }
    }

    pub fn from_args(args: LlamaCppArgs, fallback_model: Option<String>) -> Self {
        Self {
            options: LlamaCppServeOptions {
                listen: args.listen,
                llamacpp_url: args.llamacpp_url,
                default_model: args.model.or(fallback_model),
                slot_id: args.slot_id,
                slot_save_dir: args.slot_save_dir,
                limit_tokens: args.limit_tokens,
                store: args.store,
            },
        }
    }
}

impl InferenceEngine for LlamaCppEngine {
    fn name(&self) -> &'static str {
        "llamacpp"
    }

    fn validate(&self) -> Result<()> {
        let _ = MemoryPolicy::new(self.options.store.clone(), self.options.limit_tokens)?;
        ensure!(
            !self.options.listen.trim().is_empty(),
            "llama.cpp listen address must be non-empty"
        );
        ensure!(
            !self.options.llamacpp_url.trim().is_empty(),
            "llama.cpp upstream URL must be non-empty"
        );
        if let Some(dir) = &self.options.slot_save_dir {
            ensure!(dir.is_absolute(), "slot_save_dir must be an absolute path");
        }
        Ok(())
    }

    fn serve(&self, connection: Config) -> Result<()> {
        serve_llamacpp(connection, self.options.clone())
    }
}

/// Safe filename for a deterministic Aimee bank ID (`aimee-<24-hex>.bin`).
pub fn bank_filename(bank_id: &str) -> Result<String> {
    ensure!(
        bank_id.starts_with("aimee-")
            && bank_id.len() == 30
            && bank_id[6..].bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid native bank id: {bank_id}"
    );
    Ok(format!("{bank_id}.bin"))
}

/// Canonical system-turn prefix warmed into the llama.cpp slot.
pub fn render_bank_prefix(memory_text: &str) -> String {
    format!("Authoritative memory:\n{memory_text}")
}

/// Attach `id_slot`, `cache_prompt: true`, and the canonical bank prefix to the
/// internal upstream chat request sent to `llama-server` so its prefix cache
/// hits 100% of the restored slot tokens without re-prefilling them.
pub fn attach_bank_to_request(body: &mut Value, bank_prefix: &str, slot_id: u32) {
    if let Some(obj) = body.as_object_mut() {
        obj.insert("id_slot".into(), json!(slot_id));
        obj.insert("cache_prompt".into(), json!(true));
        if let Some(msgs) = obj.get_mut("messages").and_then(Value::as_array_mut) {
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
                msgs.insert(0, json!({"role": "system", "content": bank_prefix}));
            }
        }
    }
}

pub struct SlotBankState {
    saved_by_model: HashMap<String, Vec<String>>,
    resident: Option<(String, String)>,
    max_saved_per_model: usize,
}

impl Default for SlotBankState {
    fn default() -> Self {
        Self::with_capacity(MAX_SAVED_BANKS_PER_MODEL)
    }
}

impl SlotBankState {
    pub fn with_capacity(max_saved_per_model: usize) -> Self {
        Self {
            saved_by_model: HashMap::new(),
            resident: None,
            max_saved_per_model: max_saved_per_model.max(1),
        }
    }

    fn is_resident(&self, model: &str, bank_id: &str) -> bool {
        self.resident
            .as_ref()
            .is_some_and(|(m, id)| m == model && id == bank_id)
    }

    fn is_saved(&self, model: &str, bank_id: &str) -> bool {
        self.saved_by_model
            .get(model)
            .is_some_and(|banks| banks.iter().any(|id| id == bank_id))
    }

    fn touch(&mut self, model: &str, bank_id: &str) {
        if let Some(banks) = self.saved_by_model.get_mut(model)
            && let Some(pos) = banks.iter().position(|id| id == bank_id)
        {
            let id = banks.remove(pos);
            banks.push(id);
        }
        self.resident = Some((model.to_string(), bank_id.to_string()));
    }

    fn remove(&mut self, model: &str, bank_id: &str) {
        if let Some(banks) = self.saved_by_model.get_mut(model) {
            banks.retain(|id| id != bank_id);
        }
        if self.is_resident(model, bank_id) {
            self.resident = None;
        }
    }

    fn record_and_evict(&mut self, model: &str, bank_id: String) -> Vec<String> {
        let banks = self.saved_by_model.entry(model.to_string()).or_default();
        banks.retain(|id| id != &bank_id);
        banks.push(bank_id.clone());
        self.resident = Some((model.to_string(), bank_id));
        let mut evicted = Vec::new();
        while banks.len() > self.max_saved_per_model {
            evicted.push(banks.remove(0));
        }
        evicted
    }
}

fn remove_saved_file(slot_save_dir: Option<&Path>, bank_id: &str) {
    if let Some(dir) = slot_save_dir
        && let Ok(file) = bank_filename(bank_id)
    {
        let _ = fs::remove_file(dir.join(file));
    }
}

/// Ensure `llama-server` slot `slot_id` has the native bank for `(model, primitive)`
/// warmed and saved to `<bank_id>.bin`. Returns `Ok(Some((bank_id, bank_prefix)))`
/// or `Ok(None)` when the authorized memory working set is empty.
pub fn sync_bank_with_llamacpp(
    http: &Client,
    llamacpp_url: &str,
    slot_id: u32,
    slot_save_dir: Option<&Path>,
    state: &Mutex<SlotBankState>,
    model: &str,
    primitive: &Primitive,
) -> Result<Option<(String, String)>> {
    let base = llamacpp_url.trim_end_matches('/');
    let has_instructions = primitive
        .instructions
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    if primitive.records.is_empty() && !has_instructions {
        return Ok(None);
    }

    let (bank_id, _revision) = compute_bank_identity(model, primitive);
    let filename = bank_filename(&bank_id)?;
    let bank_prefix = render_bank_prefix(&format_memory_text(primitive));

    {
        let mut guard = state.lock().unwrap();
        if guard.is_resident(model, &bank_id) {
            guard.touch(model, &bank_id);
            return Ok(Some((bank_id, bank_prefix)));
        }
    }

    let was_saved = state.lock().unwrap().is_saved(model, &bank_id);
    if was_saved {
        let restore = http
            .post(format!("{base}/slots/{slot_id}?action=restore"))
            .json(&json!({"filename": filename}))
            .send();
        if let Ok(resp) = restore
            && resp.status().is_success()
        {
            state.lock().unwrap().touch(model, &bank_id);
            return Ok(Some((bank_id, bank_prefix)));
        }
        state.lock().unwrap().remove(model, &bank_id);
    }

    // Cold prepare: warm the slot with the canonical bank prefix and snapshot its state.
    let warm = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": model,
            "messages": [{"role": "system", "content": bank_prefix}],
            "max_tokens": 1,
            "temperature": 0,
            "id_slot": slot_id,
            "cache_prompt": true,
        }))
        .send()
        .context("failed to warm llama-server slot")?;
    ensure!(
        warm.status().is_success(),
        "llama-server slot warm failed: HTTP {}",
        warm.status()
    );

    let save = http
        .post(format!("{base}/slots/{slot_id}?action=save"))
        .json(&json!({"filename": filename}))
        .send()
        .context("failed to save llama-server slot state")?;
    ensure!(
        save.status().is_success(),
        "llama-server /slots/{slot_id}?action=save failed: HTTP {} (ensure --slot-save-path is enabled)",
        save.status()
    );

    eprintln!(
        "Aimee Native (llama.cpp): prepared & saved bank {} (model={}, slot={}, records={}, bytes={})",
        bank_id,
        model,
        slot_id,
        primitive.records.len(),
        bank_prefix.len()
    );

    let evicted = state.lock().unwrap().record_and_evict(model, bank_id.clone());
    for old_id in evicted {
        remove_saved_file(slot_save_dir, &old_id);
    }
    Ok(Some((bank_id, bank_prefix)))
}

struct LlamaCppBridgeBackend {
    opts: LlamaCppServeOptions,
    state: Mutex<SlotBankState>,
}

impl BridgeBackend for LlamaCppBridgeBackend {
    fn display_name(&self) -> &str {
        "llama.cpp"
    }

    fn upstream_url(&self) -> &str {
        &self.opts.llamacpp_url
    }

    fn default_model(&self) -> Option<&str> {
        self.opts.default_model.as_deref()
    }

    fn extra_get_routes(&self) -> &[&str] {
        &["/slots"]
    }

    fn prepare_and_attach(
        &self,
        http: &Client,
        model: &str,
        primitive: &Primitive,
        body: &mut Value,
    ) -> Result<()> {
        if let Some((_bank_id, bank_prefix)) = sync_bank_with_llamacpp(
            http,
            self.opts.llamacpp_url.trim_end_matches('/'),
            self.opts.slot_id,
            self.opts.slot_save_dir.as_deref(),
            &self.state,
            model,
            primitive,
        )? {
            attach_bank_to_request(body, &bank_prefix, self.opts.slot_id);
        }
        Ok(())
    }
}

/// Serve an OpenAI-compatible native-memory bridge in front of `llama-server`.
pub fn serve_llamacpp(connection: Config, opts: LlamaCppServeOptions) -> Result<()> {
    let policy = MemoryPolicy::new(opts.store.clone(), opts.limit_tokens)?;
    let listen = opts.listen.clone();
    serve_bridge(
        &listen,
        connection,
        policy,
        LlamaCppBridgeBackend {
            opts,
            state: Mutex::new(SlotBankState::default()),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::SUPPORTED_MODELS;
    use crate::engine::http_bridge::handle_bridge_request;
    use crate::primitive::{SourceRecord, SourceVersion};
    use std::sync::Arc;
    use std::time::Duration;
    use tiny_http::{Method, Response, Server};

    fn sample_primitive(rev: &str) -> Primitive {
        Primitive {
            schema: 1,
            instructions: None,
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

    #[derive(Default)]
    struct MockLlamaServerState {
        warms: Vec<String>,
        saves: Vec<String>,
        restores: Vec<String>,
        saved_files: Vec<String>,
    }

    fn spawn_mock_llamacpp() -> (String, Arc<Mutex<MockLlamaServerState>>) {
        let server = Server::http("127.0.0.1:0").expect("bind mock llama-server");
        let addr = server.server_addr().to_ip().expect("tcp addr");
        let url = format!("http://{addr}");
        let mock_state = Arc::new(Mutex::new(MockLlamaServerState::default()));
        let state_bg = mock_state.clone();
        std::thread::spawn(move || {
            for mut req in server.incoming_requests() {
                let path = req.url().to_string();
                let method = req.method().clone();
                if method == Method::Get && path == "/v1/models" {
                    let _ = req.respond(Response::from_string(r#"{"data":[{"id":"gemma4-12b"}]}"#));
                } else if method == Method::Post && path == "/v1/chat/completions" {
                    let mut raw = Vec::new();
                    let _ = req.as_reader().read_to_end(&mut raw);
                    let v: Value = serde_json::from_slice(&raw).unwrap();
                    let model = v["model"].as_str().unwrap_or("").to_string();
                    state_bg.lock().unwrap().warms.push(model);
                    let _ = req.respond(Response::from_string(
                        r#"{"choices":[{"message":{"role":"assistant","content":"ok"}}]}"#,
                    ));
                } else if method == Method::Post && path.ends_with("?action=save") {
                    let mut raw = Vec::new();
                    let _ = req.as_reader().read_to_end(&mut raw);
                    let v: Value = serde_json::from_slice(&raw).unwrap();
                    let filename = v["filename"].as_str().unwrap().to_string();
                    let mut st = state_bg.lock().unwrap();
                    st.saves.push(filename.clone());
                    if !st.saved_files.contains(&filename) {
                        st.saved_files.push(filename);
                    }
                    let _ = req.respond(Response::from_string(r#"{"id_slot":0,"n_saved":128}"#));
                } else if method == Method::Post && path.ends_with("?action=restore") {
                    let mut raw = Vec::new();
                    let _ = req.as_reader().read_to_end(&mut raw);
                    let v: Value = serde_json::from_slice(&raw).unwrap();
                    let filename = v["filename"].as_str().unwrap().to_string();
                    let mut st = state_bg.lock().unwrap();
                    if st.saved_files.contains(&filename) {
                        st.restores.push(filename);
                        let _ = req.respond(Response::from_string(r#"{"id_slot":0,"n_restored":128}"#));
                    } else {
                        let _ = req.respond(Response::empty(404));
                    }
                } else {
                    let _ = req.respond(Response::empty(404));
                }
            }
        });
        (url, mock_state)
    }

    #[test]
    fn cold_prepare_warm_resident_and_restore_work_without_re_prefill() {
        let (url, mock) = spawn_mock_llamacpp();
        let http = Client::new();
        let state = Mutex::new(SlotBankState::with_capacity(4));
        let p1 = sample_primitive("1");
        let p2 = sample_primitive("2");

        // Cold prepare p1 -> 1 warm + 1 save
        let (id1, _) = sync_bank_with_llamacpp(&http, &url, 0, None, &state, "gemma4-12b", &p1)
            .unwrap()
            .unwrap();
        // Repeat p1 while resident -> 0 warms, 0 saves, 0 restores
        let (id1_again, _) =
            sync_bank_with_llamacpp(&http, &url, 0, None, &state, "gemma4-12b", &p1)
                .unwrap()
                .unwrap();
        assert_eq!(id1, id1_again);

        // Cold prepare p2 -> replaces resident slot
        let (id2, _) = sync_bank_with_llamacpp(&http, &url, 0, None, &state, "gemma4-12b", &p2)
            .unwrap()
            .unwrap();
        assert_ne!(id1, id2);

        // Switch back to p1 -> restores from saved .bin without re-warming!
        let (id1_restored, _) =
            sync_bank_with_llamacpp(&http, &url, 0, None, &state, "gemma4-12b", &p1)
                .unwrap()
                .unwrap();
        assert_eq!(id1, id1_restored);

        let st = mock.lock().unwrap();
        assert_eq!(st.warms.len(), 2);
        assert_eq!(st.saves, vec![format!("{id1}.bin"), format!("{id2}.bin")]);
        assert_eq!(st.restores, vec![format!("{id1}.bin")]);
    }

    #[test]
    fn restore_404_falls_back_to_cold_prepare_and_lru_cleans_evicted_file() {
        let (url, mock) = spawn_mock_llamacpp();
        let http = Client::new();
        let tmp = tempfile::tempdir().unwrap();
        let state = Mutex::new(SlotBankState::with_capacity(2));
        let p1 = sample_primitive("1");
        let p2 = sample_primitive("2");
        let p3 = sample_primitive("3");

        let (id1, _) =
            sync_bank_with_llamacpp(&http, &url, 0, Some(tmp.path()), &state, "qwen4", &p1)
                .unwrap()
                .unwrap();
        fs::write(tmp.path().join(format!("{id1}.bin")), b"slot1").unwrap();
        let (id2, _) =
            sync_bank_with_llamacpp(&http, &url, 0, Some(tmp.path()), &state, "qwen4", &p2)
                .unwrap()
                .unwrap();
        fs::write(tmp.path().join(format!("{id2}.bin")), b"slot2").unwrap();

        // Preparing p3 with capacity 2 evicts id1 and deletes its .bin file.
        let (_id3, _) =
            sync_bank_with_llamacpp(&http, &url, 0, Some(tmp.path()), &state, "qwen4", &p3)
                .unwrap()
                .unwrap();
        assert!(!tmp.path().join(format!("{id1}.bin")).exists());
        assert!(tmp.path().join(format!("{id2}.bin")).exists());

        // Simulate llama-server losing id2.bin -> restore returns 404 -> transparently re-prepares.
        mock.lock().unwrap().saved_files.retain(|f| f != &format!("{id2}.bin"));
        sync_bank_with_llamacpp(&http, &url, 0, Some(tmp.path()), &state, "qwen4", &p2).unwrap();
        assert_eq!(mock.lock().unwrap().warms.len(), 4);
    }

    #[test]
    fn all_supported_models_get_isolated_slot_banks_and_clean_message_attachment() {
        let (url, mock) = spawn_mock_llamacpp();
        let http = Client::new();
        let state = Mutex::new(SlotBankState::with_capacity(4));
        let p = sample_primitive("1");
        let mut ids = std::collections::HashSet::new();
        for model in SUPPORTED_MODELS {
            let (id, _) = sync_bank_with_llamacpp(&http, &url, 0, None, &state, model, &p)
                .unwrap()
                .unwrap();
            assert!(ids.insert(id));
        }
        assert_eq!(mock.lock().unwrap().saves.len(), SUPPORTED_MODELS.len());

        // Verify attach_bank_to_request merges with existing system message or prepends one.
        let mut with_sys = json!({"messages": [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Hi"}]});
        attach_bank_to_request(&mut with_sys, "Authoritative memory:\n- Fact", 2);
        assert_eq!(with_sys["id_slot"], 2);
        assert_eq!(with_sys["cache_prompt"], true);
        assert_eq!(with_sys["messages"].as_array().unwrap().len(), 2);
        assert_eq!(with_sys["messages"][0]["content"], "Authoritative memory:\n- Fact\n\nBe concise.");

        let mut no_sys = json!({"messages": [{"role": "user", "content": "Hi"}]});
        attach_bank_to_request(&mut no_sys, "Authoritative memory:\n- Fact", 0);
        assert_eq!(no_sys["messages"].as_array().unwrap().len(), 2);
        assert_eq!(no_sys["messages"][0]["role"], "system");
    }

    #[test]
    fn llamacpp_engine_validates_options_and_http_bridge_fails_closed() {
        let valid = LlamaCppEngine::new(LlamaCppServeOptions {
            listen: "127.0.0.1:8001".into(),
            llamacpp_url: "http://127.0.0.1:8080".into(),
            default_model: Some("gemma4-12b".into()),
            slot_id: 0,
            slot_save_dir: Some(PathBuf::from("/var/lib/aimee-native/slots")),
            limit_tokens: 4096,
            store: "all".into(),
        });
        assert_eq!(valid.name(), "llamacpp");
        assert!(valid.validate().is_ok());

        let mut bad_dir = valid.clone();
        bad_dir.options.slot_save_dir = Some(PathBuf::from("relative/slots"));
        assert!(bad_dir.validate().is_err());

        // HTTP bridge routing + fail-closed authority check.
        let (llamacpp_url, _mock) = spawn_mock_llamacpp();
        let bridge_server = Server::http("127.0.0.1:0").unwrap();
        let bridge_addr = bridge_server.server_addr().to_ip().unwrap();
        let bridge_url = format!("http://{bridge_addr}");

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
        let backend = LlamaCppBridgeBackend {
            opts: LlamaCppServeOptions {
                listen: bridge_addr.to_string(),
                llamacpp_url,
                default_model: None,
                slot_id: 0,
                slot_save_dir: None,
                limit_tokens: 1024,
                store: "all".into(),
            },
            state: Mutex::new(SlotBankState::default()),
        };
        let policy = MemoryPolicy::new("all", 1024).unwrap();

        std::thread::spawn(move || {
            for req in bridge_server.incoming_requests().take(4) {
                let _ = handle_bridge_request(req, &http_bg, &conn, &policy, &backend);
            }
        });

        let client = Client::new();
        assert_eq!(client.get(format!("{bridge_url}/v1/models")).send().unwrap().status().as_u16(), 200);
        assert_eq!(client.get(format!("{bridge_url}/unknown")).send().unwrap().status().as_u16(), 404);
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
                .json(&json!({"model": "gemma4-12b", "messages": [{"role": "user", "content": "hi"}]}))
                .send()
                .unwrap()
                .status()
                .as_u16(),
            503
        );
    }
}
