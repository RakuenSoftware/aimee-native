//! Radiance native-memory bridge for `aimee-native`.
//!
//! Fetches Aimee-authorized personal memory via `POST /v1/native/primitive` (reusing the enrolled
//! mTLS thin-client profile), prepares & warms a named KV + Gated DeltaNet bank on Radiance via
//! `POST /v1/native/banks`, evicts superseded banks via `POST /v1/native/banks/delete`, and forwards
//! `/v1/chat/completions` with `native_bank_id` while keeping memory outside the chat prompt.

use crate::Config;
use crate::primitive::{
    Primitive, fetch_baseline_with_store_and_context, fetch_with_store_and_context, validate_store,
};
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tiny_http::{Header, Method, Response, Server, StatusCode};

#[derive(Clone, Debug)]
pub struct RadianceServeOptions {
    pub listen: String,
    pub radiance_url: String,
    pub default_model: Option<String>,
    pub limit_tokens: u32,
    pub store: String,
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
    hasher.update(model.as_bytes());
    hasher.update(b"\n");
    if let Some(instr) = primitive.instructions.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        hasher.update(b"instructions:");
        hasher.update(instr.as_bytes());
        hasher.update(b"\n");
    }
    hasher.update(rev_joined.as_bytes());
    let digest = hex::encode(hasher.finalize());
    (format!("aimee-{}", &digest[..24]), format!("sha256:{}", &digest[..16]))
}

/// Render prioritized persona/role instructions (first up to 4k tokens) followed
/// by Aimee memory records into canonical text for Radiance's native-bank prefill.
pub fn format_memory_text(primitive: &Primitive) -> String {
    let mut out = String::new();
    if let Some(instr) = primitive.instructions.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str(instr);
    }
    for rec in &primitive.records {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("- ");
        out.push_str(rec.content.trim());
    }
    out
}

const MAX_TASK_HINT_BYTES: usize = 1024;

fn extract_message_text(msg: &Value) -> Option<String> {
    match msg.get("content") {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(truncate_utf8(s.trim(), MAX_TASK_HINT_BYTES)),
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

/// Extract a `task_hint` from an OpenAI chat request body.
/// Prefers the latest non-empty `user` message; falls back to the latest non-empty
/// `assistant`, `tool`, or `system` message when a compacted tool-use loop has no
/// `role: "user"` messages left in the window.
pub fn extract_task_hint(body: &Value) -> Option<String> {
    let msgs = body.get("messages")?.as_array()?;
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
    None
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

/// Maximum number of warm native banks retained concurrently per model before
/// evicting the least-recently-used bank. Keeping multiple banks warm avoids
/// prepare/delete thrashing when concurrent sessions or helper/classifier turns
/// alternate between distinct memory sets on the same model.
pub const MAX_WARM_BANKS_PER_MODEL: usize = 8;

pub struct BankState {
    /// Warm prepared bank IDs per model, ordered from least-recently-used (front)
    /// to most-recently-used (back).
    warm_by_model: HashMap<String, Vec<String>>,
    max_warm_per_model: usize,
}

impl Default for BankState {
    fn default() -> Self {
        Self::with_capacity(MAX_WARM_BANKS_PER_MODEL)
    }
}

impl BankState {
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

    fn remove(&mut self, model: &str, bank_id: &str) {
        if let Some(banks) = self.warm_by_model.get_mut(model) {
            banks.retain(|id| id != bank_id);
        }
    }

    /// Record `bank_id` as most-recently-used for `model`, returning any evicted LRU bank IDs.
    fn record_and_evict(&mut self, model: &str, bank_id: String) -> Vec<String> {
        let banks = self.warm_by_model.entry(model.to_string()).or_default();
        banks.retain(|id| id != &bank_id);
        banks.push(bank_id);
        let mut evicted = Vec::new();
        while banks.len() > self.max_warm_per_model {
            evicted.push(banks.remove(0));
        }
        evicted
    }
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
    let base = radiance_url.trim_end_matches('/');
    let has_instructions = primitive
        .instructions
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    if primitive.records.is_empty() && !has_instructions {
        // Do not evict warm banks for `model`: other concurrent sessions or
        // turns on the same model may still be using them.
        return Ok(None);
    }

    let (bank_id, revision) = compute_bank_identity(model, primitive);
    let already_warm = state.lock().unwrap().contains(model, &bank_id);
    if already_warm {
        // Verify Radiance still holds the bank (e.g. after a Radiance restart or eviction).
        let still_present = http
            .get(format!("{base}/v1/native/banks?model={model}"))
            .send()
            .ok()
            .and_then(|r| r.json::<Value>().ok())
            .and_then(|v| {
                v.get("banks")?
                    .as_array()?
                    .iter()
                    .find(|b| b.get("id").and_then(|id| id.as_str()) == Some(bank_id.as_str()))
                    .map(|_| true)
            })
            .unwrap_or(false);
        if still_present {
            state.lock().unwrap().touch(model, &bank_id);
            return Ok(Some(bank_id));
        }
        state.lock().unwrap().remove(model, &bank_id);
    }

    let text = format_memory_text(primitive);
    let resp = http
        .post(format!("{base}/v1/native/banks"))
        .json(&json!({
            "model": model,
            "id": bank_id,
            "revision": revision,
            "text": text,
        }))
        .send()
        .context("failed to reach Radiance /v1/native/banks")?;
    ensure!(
        resp.status().is_success(),
        "Radiance /v1/native/banks failed: HTTP {}",
        resp.status()
    );
    eprintln!(
        "Aimee Native (Radiance): prepared bank {} (model={}, records={}, bytes={})",
        bank_id,
        model,
        primitive.records.len(),
        text.len()
    );

    let evicted = state.lock().unwrap().record_and_evict(model, bank_id.clone());
    for old_id in evicted {
        let _ = http
            .post(format!("{base}/v1/native/banks/delete"))
            .json(&json!({"model": model, "id": old_id}))
            .send();
    }
    Ok(Some(bank_id))
}

/// Serve an OpenAI-compatible HTTP bridge in front of Radiance backed by Aimee native memory.
pub fn serve_radiance(connection: Config, opts: RadianceServeOptions) -> Result<()> {
    ensure!(
        (64..=8192).contains(&opts.limit_tokens),
        "limit_tokens must be between 64 and 8192"
    );
    validate_store(&opts.store)?;
    let server = Server::http(&opts.listen)
        .map_err(|e| anyhow::anyhow!("failed to bind {}: {e}", opts.listen))?;
    let http = Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .context("failed to build HTTP client")?;
    let state = Arc::new(Mutex::new(BankState::default()));
    let conn = Arc::new(connection);
    let opts = Arc::new(opts);

    eprintln!(
        "Aimee Native (Radiance): listening on http://{} -> {} (store={})",
        opts.listen, opts.radiance_url, opts.store
    );

    for request in server.incoming_requests() {
        let http = http.clone();
        let state = state.clone();
        let conn = conn.clone();
        let opts = opts.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle_request(request, &http, &state, &conn, &opts) {
                eprintln!("Aimee Native (Radiance) error: {e:#}");
            }
        });
    }
    Ok(())
}

fn json_error(status: u16, msg: &str) -> Response<std::io::Cursor<Vec<u8>>> {
    let body = serde_json::to_vec(&json!({"error": {"message": msg, "type": "aimee_native_error"}}))
        .unwrap_or_default();
    let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    Response::from_data(body)
        .with_status_code(StatusCode(status))
        .with_header(header)
}

fn handle_request(
    mut req: tiny_http::Request,
    http: &Client,
    state: &Mutex<BankState>,
    conn: &Config,
    opts: &RadianceServeOptions,
) -> Result<()> {
    let base = opts.radiance_url.trim_end_matches('/');
    let path = req.url().to_string();

    if *req.method() == Method::Get && (path == "/v1/models" || path == "/health" || path == "/v1/health") {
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
        req.respond(Response::from_data(bytes).with_status_code(StatusCode(status)).with_header(header))?;
        return Ok(());
    }

    if *req.method() == Method::Post && (path == "/v1/chat/completions" || path == "/chat/completions") {
        let mut req_persona: Option<String> = None;
        let mut req_role: Option<String> = None;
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
            .map(str::to_string)
            .or_else(|| opts.default_model.clone())
            .unwrap_or_default();

        let mut primitive = if let Some(task_hint) = extract_task_hint(&body) {
            match fetch_with_store_and_context(
                http,
                conn,
                &task_hint,
                opts.limit_tokens,
                &opts.store,
                req_persona.as_deref(),
                req_role.as_deref(),
            ) {
                Ok(p) => p,
                Err(e) => {
                    req.respond(json_error(503, &format!("Aimee memory authority unavailable: {e}")))?;
                    return Ok(());
                }
            }
        } else {
            Primitive {
                schema: 1,
                instructions: None,
                records: Vec::new(),
            }
        };

        if primitive.records.is_empty() {
            match fetch_baseline_with_store_and_context(
                http,
                conn,
                opts.limit_tokens,
                &opts.store,
                req_persona.as_deref(),
                req_role.as_deref(),
            ) {
                Ok(mut baseline) if !baseline.records.is_empty() || baseline.instructions.is_some() => {
                    if baseline.instructions.is_none() {
                        baseline.instructions = primitive.instructions.take();
                    }
                    primitive = baseline;
                }
                Ok(_) => {}
                Err(e) => {
                    eprintln!("Aimee Native (Radiance) baseline recall fallback failed: {e:#}");
                }
            }
        }

        match sync_bank_with_radiance(http, base, state, &model, &primitive) {
            Ok(Some(bank_id)) => {
                if let Some(obj) = body.as_object_mut() {
                    obj.insert("native_bank_id".to_string(), Value::String(bank_id));
                }
            }
            Ok(None) => {}
            Err(e) => {
                req.respond(json_error(502, &format!("Radiance native-bank prepare failed: {e}")))?;
                return Ok(());
            }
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
    req.respond(json_error(404, &format!("unsupported route: {} {}", method, path)))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::{SourceRecord, SourceVersion};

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
                    let list: Vec<Value> = state_bg
                        .lock()
                        .unwrap()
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
        // Alternating back and forth should hit warm banks with zero extra prepares or deletes.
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
        // Touch id1 so id2 becomes least-recently-used.
        sync_bank_with_radiance(&http, &url, &state, "qwen4", &p1).unwrap();
        // Preparing id3 should evict id2 (LRU), keeping id1 and id3 warm.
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
            records: Vec::new(),
        };

        let id1 = sync_bank_with_radiance(&http, &url, &state, "qwen4", &p1)
            .unwrap()
            .unwrap();
        assert_eq!(
            sync_bank_with_radiance(&http, &url, &state, "qwen4", &empty).unwrap(),
            None
        );
        // Bank id1 should still be warm without re-preparing.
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

        // Instructions alone (without memory records) still prepare a warm bank.
        let (url, mock) = spawn_mock_radiance();
        let http = Client::new();
        let state = Mutex::new(BankState::with_capacity(4));
        let instr_only = Primitive {
            schema: 1,
            instructions: Some("## Persona\nEngineer".into()),
            records: Vec::new(),
        };
        let id = sync_bank_with_radiance(&http, &url, &state, "qwen4", &instr_only)
            .unwrap()
            .unwrap();
        assert_eq!(mock.lock().unwrap().banks, vec![id]);
    }
}
