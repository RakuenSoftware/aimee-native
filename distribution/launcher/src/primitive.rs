//! Model-neutral source rows from the enrolled Aimee server. Encoding belongs
//! to the inference host, which already has the selected model's weights.
use crate::Config;
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct SourceVersion {
    pub schema_version: u32,
    pub owner_id: String,
    pub record_id: String,
    pub record_revision: String,
}

#[derive(Clone, Debug, Deserialize)]
struct NativeSourceVersion {
    commit: String,
    operation: u64,
    belief: u64,
}

#[derive(Clone, Debug, Deserialize)]
struct NativeSource {
    entity: String,
    field: String,
    #[serde(default)]
    selector: String,
    version: NativeSourceVersion,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum WireSourceRecord {
    Legacy {
        #[serde(default)]
        id: u64,
        content: String,
        version: SourceVersion,
    },
    NativeTyped {
        native_source: NativeSource,
        text: String,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(from = "WireSourceRecord")]
pub struct SourceRecord {
    pub id: u64,
    pub content: String,
    pub version: SourceVersion,
}

impl From<WireSourceRecord> for SourceRecord {
    fn from(wire: WireSourceRecord) -> Self {
        match wire {
            WireSourceRecord::Legacy { id, content, version } => Self { id, content, version },
            WireSourceRecord::NativeTyped { native_source, text } => {
                let record_id = if native_source.selector.is_empty() {
                    native_source.field
                } else {
                    format!("{}:{}", native_source.field, native_source.selector)
                };
                let record_revision = format!(
                    "{}/{}@{}",
                    native_source.version.commit,
                    native_source.version.operation,
                    native_source.version.belief
                );
                Self {
                    id: 0,
                    content: text,
                    version: SourceVersion {
                        schema_version: 1,
                        owner_id: native_source.entity,
                        record_id,
                        record_revision,
                    },
                }
            }
        }
    }
}

fn is_lowercase_uuid(s: &str) -> bool {
    s.len() == 36
        && s.bytes().enumerate().all(|(i, b)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                b == b'-'
            } else {
                b.is_ascii_hexdigit() && !b.is_ascii_uppercase()
            }
        })
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PrefetchHint {
    pub kind: String,
    pub value: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Primitive {
    pub schema: u32,
    /// Optional prioritized persona + role instructions (Slot 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Optional per-model rendered Native CLI Tool Bank (Slot 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_bank: Option<String>,
    /// Authoritative digest of Slot 1 (`sha256:...`) for bank cache identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_bank_digest: Option<String>,
    /// Optional deterministic path/symbol prefetch hints from `/v1/native/primitive`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prefetch_hints: Vec<PrefetchHint>,
    /// Resolved bounded local-index prefetch text appended to Slot 2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefetch_context: Option<String>,
    pub records: Vec<SourceRecord>,
}

impl Primitive {
    /// Returns `true` if Slot 0 (persona/role instructions) or Slot 1 (tool bank) is non-empty.
    pub fn has_static_content(&self) -> bool {
        self.instructions
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || self
                .tool_bank
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
    }

    /// Returns `true` when no static slots and no dynamic memory records are present.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty() && !self.has_static_content()
    }

    /// Clone only the immutable static prefix slots (Slot 0 + Slot 1), dropping
    /// dynamic Slot 2 records and prefetch context.
    pub fn static_only(&self) -> Self {
        Self {
            schema: self.schema,
            instructions: self.instructions.clone(),
            tool_bank: self.tool_bank.clone(),
            tool_bank_digest: self.tool_bank_digest.clone(),
            prefetch_hints: Vec::new(),
            prefetch_context: None,
            records: Vec::new(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.schema == 1, "unsupported memory primitive");
        ensure!(self.records.len() <= 32, "memory working set exceeds limit");
        let mut seen = HashSet::new();
        for record in &self.records {
            let v = &record.version;
            ensure!(!record.content.is_empty(), "invalid source record");
            ensure!(record.content.len() <= 1 << 20, "source record exceeds limit");
            ensure!(v.schema_version == 1, "source revision does not match record");
            ensure!(is_lowercase_uuid(&v.owner_id), "invalid source owner");
            ensure!(!v.record_id.is_empty(), "invalid source record");
            ensure!(!v.record_revision.is_empty(), "invalid source revision");
            if record.id > 0 {
                ensure!(
                    v.record_id == record.id.to_string(),
                    "source revision does not match record"
                );
                ensure!(
                    v.record_revision.bytes().all(|b| b.is_ascii_digit()),
                    "invalid source revision"
                );
            }
            ensure!(
                seen.insert((v.owner_id.as_str(), v.record_id.as_str())),
                "duplicate source record"
            );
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

/// Parameters for a single `POST /v1/native/primitive` call.
#[derive(Clone, Debug)]
pub struct FetchRequest<'a> {
    /// Lexical hint for turn-specific recall (`None` when `session_start == true`).
    pub query: Option<&'a str>,
    /// Request session-baseline recall (`session_start: true`).
    pub session_start: bool,
    pub limit_tokens: u32,
    pub store: &'a str,
    pub persona: Option<&'a str>,
    pub role: Option<&'a str>,
    pub project: Option<&'a str>,
    pub workspace: Option<&'a str>,
    pub cwd: Option<&'a str>,
    /// When `Some`, verifies the live thin-client enrollment matches this recipient.
    pub expected_recipient: Option<&'a str>,
}

impl<'a> FetchRequest<'a> {
    pub fn query(query: &'a str, limit_tokens: u32, store: &'a str) -> Self {
        Self {
            query: Some(query),
            session_start: false,
            limit_tokens,
            store,
            persona: None,
            role: None,
            project: None,
            workspace: None,
            cwd: None,
            expected_recipient: None,
        }
    }

    pub fn baseline(limit_tokens: u32, store: &'a str) -> Self {
        Self {
            query: None,
            session_start: true,
            limit_tokens,
            store,
            persona: None,
            role: None,
            project: None,
            workspace: None,
            cwd: None,
            expected_recipient: None,
        }
    }

    fn to_payload(&self) -> Result<serde_json::Value> {
        let mut payload = if self.session_start {
            serde_json::json!({
                "session_start": true,
                "limit_tokens": self.limit_tokens,
                "store": self.store,
            })
        } else {
            let query = self.query.context("missing memory query")?;
            ensure!(!query.trim().is_empty() && query.len() <= 16384, "invalid memory query");
            serde_json::json!({
                "task_hint": query,
                "limit_tokens": self.limit_tokens,
                "store": self.store,
            })
        };
        if let Some(p) = self.persona.filter(|s| !s.trim().is_empty()) {
            payload["persona"] = serde_json::Value::String(p.trim().to_string());
        }
        if let Some(r) = self.role.filter(|s| !s.trim().is_empty()) {
            payload["role"] = serde_json::Value::String(r.trim().to_string());
        }
        if let Some(proj) = self.project.filter(|s| !s.trim().is_empty()) {
            payload["project"] = serde_json::Value::String(proj.trim().to_string());
        }
        if let Some(ws) = self.workspace.filter(|s| !s.trim().is_empty()) {
            payload["workspace"] = serde_json::Value::String(ws.trim().to_string());
        }
        if let Some(cwd) = self.cwd.filter(|s| !s.trim().is_empty()) {
            payload["cwd"] = serde_json::Value::String(cwd.trim().to_string());
        }
        Ok(payload)
    }
}

/// Fetch a primitive using the configured connection (thin-client mTLS or token file).
pub fn fetch_request(
    http: &Client,
    connection: &Config,
    req: &FetchRequest<'_>,
) -> Result<Primitive> {
    ensure!((64..=8192).contains(&req.limit_tokens), "invalid memory budget");
    validate_store(req.store)?;
    let payload = req.to_payload()?;
    let bytes = crate::thin_client::post_json(
        http,
        connection,
        "/v1/native/primitive",
        &payload,
        req.expected_recipient,
        true,
    )?;
    let primitive: Primitive = serde_json::from_slice(&bytes).context("invalid memory primitive")?;
    primitive.validate()?;
    Ok(primitive)
}

/// Fetch a primitive using an explicit HTTP client, endpoint, and bearer token.
pub fn fetch_with_token_request(
    http: &Client,
    endpoint: &str,
    token: &str,
    req: &FetchRequest<'_>,
) -> Result<Primitive> {
    ensure!((64..=8192).contains(&req.limit_tokens), "invalid memory budget");
    validate_store(req.store)?;
    let payload = req.to_payload()?;
    let bytes = crate::thin_client::post_json_with_token(
        http,
        endpoint,
        token,
        "/v1/native/primitive",
        &payload,
        true,
    )?;
    let primitive: Primitive = serde_json::from_slice(&bytes).context("invalid memory primitive")?;
    primitive.validate()?;
    Ok(primitive)
}

pub fn fetch(http: &Client, connection: &Config, query: &str, limit_tokens: u32) -> Result<Primitive> {
    fetch_request(http, connection, &FetchRequest::query(query, limit_tokens, "user"))
}

pub fn fetch_with_token(
    http: &Client,
    endpoint: &str,
    token: &str,
    query: &str,
    limit_tokens: u32,
) -> Result<Primitive> {
    fetch_with_token_request(
        http,
        endpoint,
        token,
        &FetchRequest::query(query, limit_tokens, "user"),
    )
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

    #[test]
    fn fetch_request_builds_query_and_baseline_payloads() {
        let mut q = FetchRequest::query("hello", 1024, "all");
        q.persona = Some("  dev ");
        q.role = Some("reviewer");
        let qp = q.to_payload().unwrap();
        assert_eq!(qp["task_hint"], "hello");
        assert_eq!(qp["store"], "all");
        assert_eq!(qp["persona"], "dev");
        assert_eq!(qp["role"], "reviewer");

        let b = FetchRequest::baseline(2048, "kb").to_payload().unwrap();
        assert_eq!(b["session_start"], true);
        assert_eq!(b["limit_tokens"], 2048);
        assert_eq!(b["store"], "kb");
        assert!(b.get("task_hint").is_none());
    }

    #[test]
    fn accepts_native_typed_fact_rows_and_rejects_duplicates() {
        let payload = r#"{
            "schema": 1,
            "records": [
                {
                    "id": 7,
                    "content": "ordinary L3 memory",
                    "version": {
                        "schema_version": 1,
                        "owner_id": "00000000-0000-0000-0000-000000000001",
                        "record_id": "7",
                        "record_revision": "3"
                    }
                },
                {
                    "native_source": {
                        "entity": "00000000-0000-0000-0000-000000000002",
                        "field": "memory/fact",
                        "selector": "fact-a",
                        "version": {
                            "commit": "00000000-0000-0000-0000-0000000000aa",
                            "operation": 1,
                            "belief": 42
                        }
                    },
                    "text": "Source-bound Model interpretation: zenogias desktop release tool."
                },
                {
                    "native_source": {
                        "entity": "00000000-0000-0000-0000-000000000002",
                        "field": "memory/fact",
                        "selector": "fact-b",
                        "version": {
                            "commit": "00000000-0000-0000-0000-0000000000bb",
                            "operation": 2,
                            "belief": 43
                        }
                    },
                    "text": "Second distinct fact on same entity."
                }
            ]
        }"#;
        let p: Primitive = serde_json::from_str(payload).unwrap();
        p.validate().unwrap();
        assert_eq!(p.records.len(), 3);
        assert_eq!(p.records[1].version.owner_id, "00000000-0000-0000-0000-000000000002");
        assert_eq!(p.records[1].version.record_id, "memory/fact:fact-a");
        assert_eq!(p.records[1].version.record_revision, "00000000-0000-0000-0000-0000000000aa/1@42");

        let mut dup = p.clone();
        dup.records.push(p.records[1].clone());
        assert!(dup.validate().is_err());

        let mut bad_owner = p.clone();
        bad_owner.records[1].version.owner_id = "not-a-uuid".into();
        assert!(bad_owner.validate().is_err());
    }

    #[test]
    fn static_only_and_emptiness_helpers_cover_tool_bank_and_strip_dynamic_slots() {
        let mut p = Primitive {
            schema: 1,
            instructions: None,
            tool_bank: None,
            tool_bank_digest: None,
            prefetch_hints: vec![PrefetchHint {
                kind: "symbol".into(),
                value: "foo".into(),
            }],
            prefetch_context: Some("prefetched".into()),
            records: Vec::new(),
        };
        assert!(p.is_empty());
        assert!(!p.has_static_content());

        p.tool_bank = Some("# Aimee Native CLI Tool".into());
        p.tool_bank_digest = Some("sha256:abc".into());
        assert!(!p.is_empty());
        assert!(p.has_static_content());

        let static_copy = p.static_only();
        assert_eq!(static_copy.tool_bank, p.tool_bank);
        assert_eq!(static_copy.tool_bank_digest, p.tool_bank_digest);
        assert!(static_copy.records.is_empty());
        assert!(static_copy.prefetch_hints.is_empty());
        assert!(static_copy.prefetch_context.is_none());
    }
}
