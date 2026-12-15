//! Model-neutral source rows from the enrolled Aimee server. Encoding belongs
//! to the inference host, which already has the selected model's weights.
use crate::Config;
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::io::Read;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct SourceVersion {
    pub schema_version: u32,
    pub owner_id: String,
    pub record_id: String,
    pub record_revision: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct SourceRecord {
    pub id: u64,
    pub content: String,
    pub version: SourceVersion,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Primitive {
    pub schema: u32,
    /// Optional prioritized persona + role instructions (first up to 4k tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    pub records: Vec<SourceRecord>,
}

impl Primitive {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.schema == 1, "unsupported memory primitive");
        ensure!(self.records.len() <= 32, "memory working set exceeds limit");
        let mut seen = HashSet::new();
        for record in &self.records {
            let v = &record.version;
            ensure!(record.id > 0 && !record.content.is_empty(), "invalid source record");
            ensure!(record.content.len() <= 1 << 20, "source record exceeds limit");
            ensure!(v.schema_version == 1 && v.record_id == record.id.to_string(),
                "source revision does not match record");
            ensure!(v.owner_id.len() == 36 && v.owner_id.bytes().enumerate().all(|(i, b)| {
                if matches!(i, 8 | 13 | 18 | 23) { b == b'-' } else { b.is_ascii_hexdigit() && !b.is_ascii_uppercase() }
            }), "invalid source owner");
            ensure!(!v.record_revision.is_empty() && v.record_revision.bytes().all(|b| b.is_ascii_digit()),
                "invalid source revision");
            ensure!(seen.insert((v.owner_id.as_str(), v.record_id.as_str())), "duplicate source record");
        }
        Ok(())
    }
}

pub fn validate_store(store: &str) -> Result<()> {
    ensure!(
        matches!(store, "user" | "kb" | "all"),
        "invalid memory store '{store}' (expected user, kb, or all)"
    );
    Ok(())
}

pub fn fetch(http: &Client, connection: &Config, query: &str, limit_tokens: u32) -> Result<Primitive> {
    fetch_with_store(http, connection, query, limit_tokens, "user")
}

pub fn fetch_with_store(
    http: &Client,
    connection: &Config,
    query: &str,
    limit_tokens: u32,
    store: &str,
) -> Result<Primitive> {
    fetch_with_store_and_context(http, connection, query, limit_tokens, store, None, None)
}

pub fn fetch_with_store_and_context(
    http: &Client,
    connection: &Config,
    query: &str,
    limit_tokens: u32,
    store: &str,
    persona: Option<&str>,
    role: Option<&str>,
) -> Result<Primitive> {
    if connection.thinclient_home.is_some() {
        let current = crate::thin_client::open(connection)?;
        return fetch_with_token_store_and_context(
            &current.http,
            &connection.endpoint,
            &current.token,
            query,
            limit_tokens,
            store,
            persona,
            role,
        );
    }
    let token = fs::read_to_string(&connection.token_file)?;
    fetch_with_token_store_and_context(
        http,
        &connection.endpoint,
        &token,
        query,
        limit_tokens,
        store,
        persona,
        role,
    )
}

/// Fetch session-baseline native memory (`session_start: true`) when a turn-specific
/// lexical hint has no matches (e.g., short tool outputs or compacted tool loops).
pub fn fetch_baseline_with_store(
    http: &Client,
    connection: &Config,
    limit_tokens: u32,
    store: &str,
) -> Result<Primitive> {
    fetch_baseline_with_store_and_context(http, connection, limit_tokens, store, None, None)
}

pub fn fetch_baseline_with_store_and_context(
    http: &Client,
    connection: &Config,
    limit_tokens: u32,
    store: &str,
    persona: Option<&str>,
    role: Option<&str>,
) -> Result<Primitive> {
    let mut payload = serde_json::json!({
        "session_start": true,
        "limit_tokens": limit_tokens,
        "store": store,
    });
    if let Some(p) = persona.filter(|s| !s.trim().is_empty()) {
        payload["persona"] = serde_json::Value::String(p.trim().to_string());
    }
    if let Some(r) = role.filter(|s| !s.trim().is_empty()) {
        payload["role"] = serde_json::Value::String(r.trim().to_string());
    }
    if connection.thinclient_home.is_some() {
        let current = crate::thin_client::open(connection)?;
        return fetch_payload(
            &current.http,
            &connection.endpoint,
            &current.token,
            payload,
            limit_tokens,
            store,
        );
    }
    let token = fs::read_to_string(&connection.token_file)?;
    fetch_payload(http, &connection.endpoint, &token, payload, limit_tokens, store)
}

pub fn fetch_for_recipient(connection: &Config, query: &str, limit_tokens: u32, recipient: &str) -> Result<Primitive> {
    fetch_for_recipient_with_options(connection, query, limit_tokens, recipient, "user", None, None)
}

pub fn fetch_for_recipient_with_options(
    connection: &Config,
    query: &str,
    limit_tokens: u32,
    recipient: &str,
    store: &str,
    persona: Option<&str>,
    role: Option<&str>,
) -> Result<Primitive> {
    let current = crate::thin_client::open(connection)?;
    ensure!(current.recipient == recipient, "Aimee enrollment changed; restart the model connection");
    fetch_with_token_store_and_context(
        &current.http,
        &connection.endpoint,
        &current.token,
        query,
        limit_tokens,
        store,
        persona,
        role,
    )
}

pub fn fetch_baseline_for_recipient_with_options(
    connection: &Config,
    limit_tokens: u32,
    recipient: &str,
    store: &str,
    persona: Option<&str>,
    role: Option<&str>,
) -> Result<Primitive> {
    let current = crate::thin_client::open(connection)?;
    ensure!(current.recipient == recipient, "Aimee enrollment changed; restart the model connection");
    let mut payload = serde_json::json!({
        "session_start": true,
        "limit_tokens": limit_tokens,
        "store": store,
    });
    if let Some(p) = persona.filter(|s| !s.trim().is_empty()) {
        payload["persona"] = serde_json::Value::String(p.trim().to_string());
    }
    if let Some(r) = role.filter(|s| !s.trim().is_empty()) {
        payload["role"] = serde_json::Value::String(r.trim().to_string());
    }
    fetch_payload(
        &current.http,
        &connection.endpoint,
        &current.token,
        payload,
        limit_tokens,
        store,
    )
}

pub fn fetch_with_token(http: &Client, endpoint: &str, token: &str, query: &str, limit_tokens: u32) -> Result<Primitive> {
    fetch_with_token_and_store(http, endpoint, token, query, limit_tokens, "user")
}

pub fn fetch_with_token_and_store(
    http: &Client,
    endpoint: &str,
    token: &str,
    query: &str,
    limit_tokens: u32,
    store: &str,
) -> Result<Primitive> {
    fetch_with_token_store_and_context(http, endpoint, token, query, limit_tokens, store, None, None)
}

pub fn fetch_with_token_store_and_context(
    http: &Client,
    endpoint: &str,
    token: &str,
    query: &str,
    limit_tokens: u32,
    store: &str,
    persona: Option<&str>,
    role: Option<&str>,
) -> Result<Primitive> {
    ensure!(!query.trim().is_empty() && query.len() <= 16384, "invalid memory query");
    let mut payload = serde_json::json!({
        "task_hint": query,
        "limit_tokens": limit_tokens,
        "store": store,
    });
    if let Some(p) = persona.filter(|s| !s.trim().is_empty()) {
        payload["persona"] = serde_json::Value::String(p.trim().to_string());
    }
    if let Some(r) = role.filter(|s| !s.trim().is_empty()) {
        payload["role"] = serde_json::Value::String(r.trim().to_string());
    }
    fetch_payload(http, endpoint, token, payload, limit_tokens, store)
}

fn fetch_payload(
    http: &Client,
    endpoint: &str,
    token: &str,
    payload: serde_json::Value,
    limit_tokens: u32,
    store: &str,
) -> Result<Primitive> {
    ensure!((64..=8192).contains(&limit_tokens), "invalid memory budget");
    validate_store(store)?;
    crate::validate_endpoint(endpoint)?;
    ensure!(!token.trim().is_empty(), "missing enrolled Aimee credential");
    let response = http.post(format!("{}/v1/native/primitive", endpoint.trim_end_matches('/')))
        .bearer_auth(token.trim())
        .header("Content-Type", "application/json")
        .body(serde_json::to_vec(&payload)?)
        .send()?
        .error_for_status()?;
    ensure!(response.content_length().is_none_or(|length| length <= 1 << 20), "memory primitive exceeds limit");
    let mut bytes = Vec::new();
    response.take((1 << 20) + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 1 << 20, "memory primitive exceeds limit");
    let primitive: Primitive = serde_json::from_slice(&bytes).context("invalid memory primitive")?;
    primitive.validate()?;
    Ok(primitive)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_missing_or_mismatched_source_versions() {
        let valid = r#"{"schema":1,"records":[{"id":7,"content":"fact","version":{"schema_version":1,"owner_id":"00000000-0000-0000-0000-000000000001","record_id":"7","record_revision":"3"}}]}"#;
        let p: Primitive = serde_json::from_str(valid).unwrap();
        p.validate().unwrap();
        assert!(serde_json::from_str::<Primitive>(&valid.replace("\"version\"", "\"missing\"")).is_err());
        let mut mismatch = p.clone();
        mismatch.records[0].version.record_id = "8".into();
        assert!(mismatch.validate().is_err());
        let mut duplicate = p.clone();
        duplicate.records.push(duplicate.records[0].clone());
        assert!(duplicate.validate().is_err());
    }

    #[test]
    fn validates_store_selector() {
        assert!(validate_store("user").is_ok());
        assert!(validate_store("kb").is_ok());
        assert!(validate_store("all").is_ok());
        assert!(validate_store("").is_err());
        assert!(validate_store("other").is_err());
    }
}
