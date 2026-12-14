//! Radiance native-memory bridge for `aimee-native`.
//!
//! Fetches Aimee-authorized personal memory via `POST /v1/native/primitive` (reusing the enrolled
//! mTLS thin-client profile), prepares & warms a named KV + Gated DeltaNet bank on Radiance via
//! `POST /v1/native/banks`, evicts superseded banks via `POST /v1/native/banks/delete`, and forwards
//! `/v1/chat/completions` with `native_bank_id` while keeping memory outside the chat prompt.

use crate::Config;
use crate::primitive::{Primitive, fetch_baseline_with_store, fetch_with_store, validate_store};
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

/// Deterministic bank ID and revision string from `(model, sorted record versions)`.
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
    hasher.update(rev_joined.as_bytes());
    let digest = hex::encode(hasher.finalize());
    (format!("aimee-{}", &digest[..24]), format!("sha256:{}", &digest[..16]))
}

/// Render Aimee records into canonical text for Radiance's native-bank prefill.
pub fn format_memory_text(primitive: &Primitive) -> String {
    let mut out = String::new();
    for (i, rec) in primitive.records.iter().enumerate() {
        if i > 0 {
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

#[derive(Default)]
pub struct BankState {
    /// Active prepared bank ID per model.
    active_by_model: HashMap<String, String>,
}

/// Ensure Radiance has `bank_id` prepared for `model`, evicting any superseded bank for `model`.
pub fn sync_bank_with_radiance(
    http: &Client,
    radiance_url: &str,
    state: &Mutex<BankState>,
    model: &str,
    primitive: &Primitive,
) -> Result<Option<String>> {
    let base = radiance_url.trim_end_matches('/');
    if primitive.records.is_empty() {
        let prev = state.lock().unwrap().active_by_model.remove(model);
        if let Some(old_id) = prev {
            let _ = http
                .post(format!("{base}/v1/native/banks/delete"))
                .json(&json!({"model": model, "id": old_id}))
                .send();
        }
        return Ok(None);
    }

    let (bank_id, revision) = compute_bank_identity(model, primitive);
    let already_active = state
        .lock()
        .unwrap()
        .active_by_model
        .get(model)
        .is_some_and(|cur| cur == &bank_id);
    if already_active {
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
            return Ok(Some(bank_id));
        }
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

    let prev = state
        .lock()
        .unwrap()
        .active_by_model
        .insert(model.to_string(), bank_id.clone());
    if let Some(old_id) = prev
        && old_id != bank_id
    {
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
            match fetch_with_store(http, conn, &task_hint, opts.limit_tokens, &opts.store) {
                Ok(p) => p,
                Err(e) => {
                    req.respond(json_error(503, &format!("Aimee memory authority unavailable: {e}")))?;
                    return Ok(());
                }
            }
        } else {
            Primitive { schema: 1, records: Vec::new() }
        };

        if primitive.records.is_empty() {
            match fetch_baseline_with_store(http, conn, opts.limit_tokens, &opts.store) {
                Ok(baseline) if !baseline.records.is_empty() => {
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
}
