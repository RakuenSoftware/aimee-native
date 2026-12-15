//! Shared OpenAI-compatible HTTP bridge used by all proxy-based
//! [`InferenceEngine`](super::InferenceEngine) implementations
//! (Radiance, `llama.cpp`, SGLang, MLX, Strata, and Basalt).
//!
//! Centralizes HTTP routing, `X-Aimee-Persona`/`X-Aimee-Role` header parsing,
//! Aimee authority verification (fail-closed `HTTP 503`), upstream forwarding,
//! and SSE streaming so individual engines only implement their bank-sync hook.

use super::{MemoryContext, MemoryPolicy, extract_task_hint, fetch_effective_memory};
use crate::Config;
use crate::primitive::Primitive;
use anyhow::{Context, Result};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::io::Read;
use std::sync::Arc;
use std::time::Duration;
use tiny_http::{Header, Method, Response, Server, StatusCode};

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
        std::thread::spawn(move || {
            if let Err(e) = handle_bridge_request(request, &http, &conn, &policy, backend.as_ref()) {
                eprintln!("Aimee Native ({}) error: {e:#}", backend.display_name());
            }
        });
    }
    Ok(())
}

/// Handle a single HTTP request against any [`BridgeBackend`].
pub fn handle_bridge_request<B: BridgeBackend>(
    mut req: tiny_http::Request,
    http: &Client,
    conn: &Config,
    policy: &MemoryPolicy,
    backend: &B,
) -> Result<()> {
    let base = backend.upstream_url().trim_end_matches('/');
    let path = req.url().to_string();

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
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| backend.default_model().map(str::to_string))
            .unwrap_or_default();
        if model.is_empty() {
            req.respond(json_error(400, "missing model field"))?;
            return Ok(());
        }

        let task_hint = extract_task_hint(&body);
        let ctx = MemoryContext {
            query: task_hint.as_deref(),
            persona: req_persona.as_deref(),
            role: req_role.as_deref(),
        };
        let primitive = match fetch_effective_memory(http, conn, policy, &ctx, None) {
            Ok(p) => p,
            Err(e) => {
                req.respond(json_error(
                    503,
                    &format!("Aimee memory authority unavailable: {e}"),
                ))?;
                return Ok(());
            }
        };

        if let Err(e) = backend.prepare_and_attach(http, &model, &primitive, &mut body) {
            req.respond(json_error(
                502,
                &format!("{} native-bank prepare failed: {e}", backend.display_name()),
            ))?;
            return Ok(());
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct TestBackend {
        upstream: String,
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
            Ok(())
        }
    }

    #[test]
    fn shared_http_bridge_proxies_get_routes_validates_inputs_and_fails_closed() {
        let upstream = Server::http("127.0.0.1:0").unwrap();
        let upstream_url = format!("http://{}", upstream.server_addr().to_ip().unwrap());
        std::thread::spawn(move || {
            for req in upstream.incoming_requests().take(2) {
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
        let backend = TestBackend { upstream: upstream_url };

        std::thread::spawn(move || {
            for req in bridge.incoming_requests().take(6) {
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
        assert_eq!(
            client
                .post(format!("{bridge_url}/v1/chat/completions"))
                .header("X-Aimee-Persona", "engineer")
                .header("X-Aimee-Role", "reviewer")
                .json(&json!({"model": "gemma4-12b", "messages": [{"role": "user", "content": "hi"}]}))
                .send()
                .unwrap()
                .status()
                .as_u16(),
            503
        );
    }
}
