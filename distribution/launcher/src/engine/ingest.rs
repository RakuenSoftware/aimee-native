//! Asynchronous, zero-hot-path-latency conversation ingestion from the `:8001`
//! `aimee-native` HTTP bridge into Aimee (`POST /v1/sessions/record_transcript`
//! + `POST /v1/memory/store`).
//!
//! Every completed `/v1/chat/completions` turn (streaming SSE, hybrid CLI tool
//! loop, or non-streaming JSON) is enqueued via a bounded non-blocking channel
//! (`try_send`) onto a dedicated background worker so token streaming and TTFT
//! never wait on Aimee persistence.

use crate::Config;
use reqwest::blocking::Client;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::time::Duration;

/// Bounded queue depth for asynchronous background ingestion.
const INGEST_QUEUE_CAPACITY: usize = 64;
/// Maximum number of recent turn hashes kept for in-process deduplication.
const DEDUP_RING_CAPACITY: usize = 256;
/// Upper bound on captured assistant reply bytes per turn.
const MAX_CAPTURED_REPLY_BYTES: usize = 256 * 1024;
/// Maximum per-message character budget in stored transcripts.
const MAX_TRANSCRIPT_MSG_CHARS: usize = 32 * 1024;
/// Maximum number of messages retained in a transcript snapshot.
const MAX_TRANSCRIPT_MESSAGES: usize = 128;
/// Maximum byte length of the compact episode content posted to `/v1/memory/store`.
const MAX_EPISODE_CONTENT_CHARS: usize = 4096;
/// Maximum allowed `session_id` length accepted by `aimee-server` (`is_safe_id`).
const MAX_SESSION_ID_LEN: usize = 64;

/// Live atomic telemetry for `:8001` conversation ingestion (exposed inside
/// `GET /v1/native/telemetry`).
#[derive(Default)]
pub struct IngestTelemetry {
    pub turns_enqueued: AtomicU64,
    pub transcripts_ok: AtomicU64,
    pub transcripts_err: AtomicU64,
    pub memories_ok: AtomicU64,
    pub memories_err: AtomicU64,
    pub skipped: AtomicU64,
    pub dropped_queue_full: AtomicU64,
    pub deduplicated: AtomicU64,
}

impl IngestTelemetry {
    pub fn snapshot(&self) -> Value {
        json!({
            "turns_enqueued": self.turns_enqueued.load(Ordering::Relaxed),
            "transcripts_ok": self.transcripts_ok.load(Ordering::Relaxed),
            "transcripts_err": self.transcripts_err.load(Ordering::Relaxed),
            "memories_ok": self.memories_ok.load(Ordering::Relaxed),
            "memories_err": self.memories_err.load(Ordering::Relaxed),
            "skipped": self.skipped.load(Ordering::Relaxed),
            "dropped_queue_full": self.dropped_queue_full.load(Ordering::Relaxed),
            "deduplicated": self.deduplicated.load(Ordering::Relaxed),
        })
    }
}

/// Captured pre-injection conversation context for a single completed turn.
#[derive(Clone, Debug)]
pub struct IngestTurnContext {
    pub session_id: Option<String>,
    pub model: String,
    /// Client-supplied messages captured *before* native-bank or tool-bank injection.
    pub messages: Vec<Value>,
    pub project: Option<String>,
    pub workspace: Option<String>,
    pub cwd: Option<String>,
}

/// Complete turn queued for asynchronous ingestion into Aimee.
#[derive(Clone, Debug)]
pub struct IngestTurn {
    pub ctx: IngestTurnContext,
    pub assistant_reply: String,
}

/// Sanitize a caller-supplied session ID to match `aimee-server`'s `is_safe_id`
/// invariant (ASCII alphanumeric, `-`, `_`, non-empty, <= 64 chars).
pub fn sanitize_session_id(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len().min(MAX_SESSION_ID_LEN));
    for ch in raw.trim().chars() {
        if out.len() >= MAX_SESSION_ID_LEN {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if matches!(ch, ' ' | ':' | '/' | '.') && !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// Extract plain text from an OpenAI message object (`content` string or
/// multimodal array of `{type: "text", text: "..."}`).
pub fn extract_message_text(msg: &Value) -> String {
    let Some(content) = msg.get("content") else {
        return String::new();
    };
    if let Some(s) = content.as_str() {
        return s.to_string();
    }
    if let Some(parts) = content.as_array() {
        let mut buf = String::new();
        for part in parts {
            let text = part
                .get("text")
                .and_then(Value::as_str)
                .or_else(|| part.get("content").and_then(Value::as_str));
            if let Some(t) = text
                && !t.is_empty()
            {
                if !buf.is_empty() {
                    buf.push('\n');
                }
                buf.push_str(t);
            }
        }
        return buf;
    }
    String::new()
}

/// Strip `<think>...</think>` reasoning spans from assistant output so stored
/// transcripts and memory episodes retain clean final responses.
pub fn strip_reasoning_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            rest = &after[end + "</think>".len()..];
        } else {
            // Unclosed thinking tag; drop trailing thought block.
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    let cleaned = out.trim();
    if cleaned.is_empty() {
        text.trim().to_string()
    } else {
        cleaned.to_string()
    }
}

/// Extract the visible assistant response text from a non-streaming OpenAI
/// `/v1/chat/completions` JSON response.
pub fn extract_assistant_reply_from_completion(resp: &Value) -> Option<String> {
    let msg = resp.get("choices")?.as_array()?.first()?.get("message")?;
    let content = extract_message_text(msg);
    let cleaned = strip_reasoning_blocks(&content);
    if cleaned.is_empty() {
        None
    } else {
        Some(truncate_chars(&cleaned, MAX_CAPTURED_REPLY_BYTES))
    }
}

/// Derive a stable, `is_safe_id`-compliant session ID for a conversation.
///
/// Uses the explicit `X-Aimee-Session` / `X-SmoothLLM-Session` header when
/// present; otherwise hashes the opening system prompt + first user message +
/// model + project/workspace so stateless multi-turn OpenAI clients map all
/// turns of a conversation onto the same durable Aimee session.
pub fn derive_session_id(ctx: &IngestTurnContext) -> String {
    if let Some(explicit) = ctx.session_id.as_deref().and_then(sanitize_session_id) {
        return explicit;
    }
    let mut hasher = Sha256::new();
    hasher.update(b"aimee-native-8001-session-v1\n");
    hasher.update(ctx.model.as_bytes());
    hasher.update(b"\n");
    if let Some(ref p) = ctx.project {
        hasher.update(p.as_bytes());
    }
    hasher.update(b"\n");
    if let Some(ref w) = ctx.workspace {
        hasher.update(w.as_bytes());
    }
    hasher.update(b"\n");
    if let Some(sys) = ctx
        .messages
        .iter()
        .find(|m| matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer")))
    {
        let text = extract_message_text(sys);
        hasher.update(truncate_chars(text.trim(), 512).as_bytes());
    }
    hasher.update(b"\n");
    if let Some(user) = ctx
        .messages
        .iter()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
    {
        let text = extract_message_text(user);
        hasher.update(truncate_chars(text.trim(), 1024).as_bytes());
    }
    let digest = hasher.finalize();
    format!("native8001_{}", hex_prefix(&digest, 8))
}

fn hex_prefix(bytes: &[u8], byte_count: usize) -> String {
    let mut s = String::with_capacity(byte_count * 2);
    for b in bytes.iter().take(byte_count) {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str("...");
    out
}

/// Compute a deterministic 32-hex turn fingerprint for idempotency and in-process dedup.
pub fn compute_turn_fingerprint(session_id: &str, last_user: &str, assistant_reply: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"aimee-native-turn-v1\n");
    hasher.update(session_id.as_bytes());
    hasher.update(b"\n");
    hasher.update(last_user.trim().as_bytes());
    hasher.update(b"\n");
    hasher.update(assistant_reply.trim().as_bytes());
    hex_prefix(&hasher.finalize(), 16)
}

/// Build the normalized `POST /v1/sessions/record_transcript` payload.
///
/// Aimee v1.3.1's `handle_session_record_transcript` imports external
/// observation envelopes via `aimee_frontend_claude_transcript_import`: each
/// record must carry `type` (`"user"` or `"assistant"`), matching
/// `sessionId`, and `message: {role, content}`, while top-level `client_type`
/// and `provider` are omitted so Aimee applies its default external archive
/// lane without rejecting unknown source labels.
pub fn build_record_transcript_payload(turn: &IngestTurn, session_id: &str) -> Option<Value> {
    let assistant_clean = strip_reasoning_blocks(&turn.assistant_reply);
    let mut normalized: Vec<Value> = Vec::with_capacity(turn.ctx.messages.len() + 1);
    let start_idx = turn.ctx.messages.len().saturating_sub(MAX_TRANSCRIPT_MESSAGES - 1);
    for msg in &turn.ctx.messages[start_idx..] {
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if !matches!(role, "user" | "assistant") {
            continue;
        }
        let text = extract_message_text(msg);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        normalized.push(json!({
            "type": role,
            "sessionId": session_id,
            "message": {
                "role": role,
                "content": truncate_chars(text, MAX_TRANSCRIPT_MSG_CHARS),
            },
        }));
    }
    if !assistant_clean.is_empty() {
        normalized.push(json!({
            "type": "assistant",
            "sessionId": session_id,
            "message": {
                "role": "assistant",
                "content": truncate_chars(&assistant_clean, MAX_TRANSCRIPT_MSG_CHARS),
            },
        }));
    }
    if normalized.is_empty() {
        return None;
    }
    Some(json!({
        "session_id": session_id,
        "messages": normalized,
    }))
}

/// Build the compact `POST /v1/memory/store` (`store="user"`) turn episode payload.
pub fn build_memory_episode_payload(
    turn: &IngestTurn,
    session_id: &str,
    turn_fingerprint: &str,
) -> Option<Value> {
    let last_user = turn
        .ctx
        .messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .map(extract_message_text)
        .unwrap_or_default();
    let last_user = last_user.trim();
    let assistant_clean = strip_reasoning_blocks(&turn.assistant_reply);
    if last_user.is_empty() && assistant_clean.is_empty() {
        return None;
    }
    let user_turns = turn
        .ctx
        .messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .count()
        .max(1);
    let short_hash = &turn_fingerprint[..turn_fingerprint.len().min(8)];
    let key = format!("conv:{session_id}:t{user_turns}-{short_hash}");
    let content_raw = if last_user.is_empty() {
        format!("Assistant: {assistant_clean}")
    } else if assistant_clean.is_empty() {
        format!("User: {last_user}")
    } else {
        format!("User: {last_user}\nAssistant: {assistant_clean}")
    };
    let content = truncate_chars(&content_raw, MAX_EPISODE_CONTENT_CHARS);

    let mut payload = json!({
        "store": "user",
        "tier": "L0",
        "kind": "episode",
        "key": key,
        "content": content,
        "confidence": 0.85,
        "idempotency_key": turn_fingerprint,
        "session_id": session_id,
    });
    // Personal `user` memory accepts `project` metadata but rejects `workspace`
    // (`unsupported personal runtime workspace`), so keep `workspace`/`cwd` out
    // of the user-store payload.
    if let Some(p) = turn.ctx.project.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        payload["project"] = Value::String(p.to_string());
    }
    Some(payload)
}

/// Lightweight, non-mutating incremental SSE parser that collects
/// `choices[0].delta.content` chunks from a pass-through OpenAI stream.
#[derive(Default)]
pub struct SseContentAccumulator {
    pending_line: Vec<u8>,
    content: String,
    truncated: bool,
}

impl SseContentAccumulator {
    pub fn push_chunk(&mut self, bytes: &[u8]) {
        if self.truncated {
            return;
        }
        for &b in bytes {
            if b == b'\n' {
                let line = std::mem::take(&mut self.pending_line);
                self.process_line(&line);
            } else if self.pending_line.len() < 128 * 1024 {
                self.pending_line.push(b);
            }
        }
    }

    pub fn finish(mut self) -> String {
        if !self.pending_line.is_empty() {
            let line = std::mem::take(&mut self.pending_line);
            self.process_line(&line);
        }
        strip_reasoning_blocks(&self.content)
    }

    fn process_line(&mut self, line: &[u8]) {
        if self.truncated {
            return;
        }
        let Ok(text) = std::str::from_utf8(line) else {
            return;
        };
        let trimmed = text.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            return;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return;
        };
        let Some(delta) = v
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("delta"))
        else {
            return;
        };
        if let Some(piece) = delta.get("content").and_then(Value::as_str) {
            if self.content.len() + piece.len() > MAX_CAPTURED_REPLY_BYTES {
                let rem = MAX_CAPTURED_REPLY_BYTES.saturating_sub(self.content.len());
                if rem > 0 {
                    let cut = piece
                        .char_indices()
                        .take_while(|(i, _)| *i < rem)
                        .last()
                        .map(|(i, ch)| i + ch.len_utf8())
                        .unwrap_or(0);
                    self.content.push_str(&piece[..cut]);
                }
                self.truncated = true;
            } else {
                self.content.push_str(piece);
            }
        }
    }
}

type PostSink = Arc<dyn Fn(&str, &Value) -> anyhow::Result<()> + Send + Sync>;

/// Non-blocking asynchronous worker that ingests completed `:8001` turns into Aimee.
pub struct ConversationIngestor {
    tx: SyncSender<IngestTurn>,
    telemetry: Arc<IngestTelemetry>,
}

impl ConversationIngestor {
    /// Spawn a background ingestion worker backed by the enrolled Aimee connection.
    pub fn spawn(conn: Arc<Config>, telemetry: Arc<IngestTelemetry>) -> Self {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(15))
            .tcp_nodelay(true)
            .pool_max_idle_per_host(4)
            .build()
            .unwrap_or_else(|_| Client::new());
        let sink: PostSink = Arc::new(move |path: &str, payload: &Value| {
            let mut last_err = None;
            for attempt in 0..3 {
                match crate::thin_client::post_json(&http, &conn, path, payload, None, true) {
                    Ok(_) => return Ok(()),
                    Err(err) => {
                        if crate::thin_client::is_authority_denied(&err) {
                            return Err(err);
                        }
                        let transient = err.chain().any(|cause| {
                            cause.downcast_ref::<std::io::Error>().is_some_and(|ioe| {
                                matches!(
                                    ioe.kind(),
                                    std::io::ErrorKind::ConnectionRefused
                                        | std::io::ErrorKind::NotFound
                                        | std::io::ErrorKind::BrokenPipe
                                        | std::io::ErrorKind::ConnectionReset
                                )
                            })
                        });
                        last_err = Some(err);
                        if !transient || attempt == 2 {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(100 * (attempt as u64 + 1)));
                    }
                }
            }
            Err(last_err.expect("retry loop must capture an error"))
        });
        Self::spawn_with_sink(sink, telemetry)
    }

    /// Spawn a background ingestion worker backed by a custom POST sink (used in tests).
    pub fn spawn_with_sink(sink: PostSink, telemetry: Arc<IngestTelemetry>) -> Self {
        let (tx, rx) = mpsc::sync_channel::<IngestTurn>(INGEST_QUEUE_CAPACITY);
        let tel_bg = telemetry.clone();
        let _ = std::thread::Builder::new()
            .name("aimee-native-ingest".into())
            .spawn(move || {
                let mut seen: VecDeque<String> = VecDeque::with_capacity(DEDUP_RING_CAPACITY);
                while let Ok(turn) = rx.recv() {
                    process_turn(&turn, sink.as_ref(), &tel_bg, &mut seen);
                }
            });
        Self { tx, telemetry }
    }

    /// Enqueue a completed turn without ever blocking the inference path.
    pub fn enqueue(&self, turn: IngestTurn) {
        if turn.assistant_reply.trim().is_empty() && turn.ctx.messages.is_empty() {
            self.telemetry.skipped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        match self.tx.try_send(turn) {
            Ok(()) => {
                self.telemetry
                    .turns_enqueued
                    .fetch_add(1, Ordering::Relaxed);
            }
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.telemetry
                    .dropped_queue_full
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn process_turn(
    turn: &IngestTurn,
    sink: &(dyn Fn(&str, &Value) -> anyhow::Result<()> + Send + Sync),
    telemetry: &IngestTelemetry,
    seen: &mut VecDeque<String>,
) {
    let session_id = derive_session_id(&turn.ctx);
    let last_user = turn
        .ctx
        .messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .map(extract_message_text)
        .unwrap_or_default();
    let assistant_clean = strip_reasoning_blocks(&turn.assistant_reply);
    let fingerprint = compute_turn_fingerprint(&session_id, &last_user, &assistant_clean);
    let dedup_key = format!("{session_id}:{fingerprint}");
    if seen.iter().any(|k| k == &dedup_key) {
        telemetry.deduplicated.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if seen.len() >= DEDUP_RING_CAPACITY {
        seen.pop_front();
    }
    seen.push_back(dedup_key);

    if let Some(transcript_payload) = build_record_transcript_payload(turn, &session_id) {
        match sink("/v1/sessions/record_transcript", &transcript_payload) {
            Ok(()) => {
                telemetry.transcripts_ok.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => {
                telemetry.transcripts_err.fetch_add(1, Ordering::Relaxed);
                eprintln!(
                    "aimee-native: conversation transcript ingest failed (session={session_id}): {e}"
                );
            }
        }
    } else {
        telemetry.skipped.fetch_add(1, Ordering::Relaxed);
    }

    if let Some(episode_payload) = build_memory_episode_payload(turn, &session_id, &fingerprint) {
        match sink("/v1/memory/store", &episode_payload) {
            Ok(()) => {
                telemetry.memories_ok.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => {
                telemetry.memories_err.fetch_add(1, Ordering::Relaxed);
                eprintln!(
                    "aimee-native: conversation memory episode store skipped/failed (session={session_id}): {e}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn sanitize_and_derive_session_id_is_safe_and_stable_across_turns() {
        assert_eq!(
            sanitize_session_id("  proj/my session:42  ").as_deref(),
            Some("proj_my_session_42")
        );
        assert_eq!(sanitize_session_id("!!!"), None);

        let turn1 = IngestTurnContext {
            session_id: None,
            model: "qwen4-35b-a3b".into(),
            messages: vec![
                json!({"role": "system", "content": "Be helpful."}),
                json!({"role": "user", "content": "How does Smoothinfer work?"}),
            ],
            project: Some("smoothllm".into()),
            workspace: None,
            cwd: None,
        };
        let mut turn2 = turn1.clone();
        turn2
            .messages
            .push(json!({"role": "assistant", "content": "It uses 3-slot banks."}));
        turn2
            .messages
            .push(json!({"role": "user", "content": "Tell me more about slot 2."}));

        let sid1 = derive_session_id(&turn1);
        let sid2 = derive_session_id(&turn2);
        assert!(sid1.starts_with("native8001_"));
        assert_eq!(sid1, sid2, "multi-turn stateless history must share session_id");
        assert!(sid1.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'));
    }

    #[test]
    fn strip_reasoning_blocks_preserves_visible_answer() {
        assert_eq!(
            strip_reasoning_blocks("<think>internal chain of thought</think>\nFinal answer."),
            "Final answer."
        );
        assert_eq!(
            strip_reasoning_blocks("<think>only thoughts</think>"),
            "<think>only thoughts</think>"
        );
    }

    #[test]
    fn sse_accumulator_collects_delta_content_and_strips_think() {
        let mut acc = SseContentAccumulator::default();
        acc.push_chunk(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"<think>hmm\"}}]}\n\n",
        );
        acc.push_chunk(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"</think>Hello \"}}]}\n\n",
        );
        acc.push_chunk(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"world!\"}}]}\n\ndata: [DONE]\n\n",
        );
        assert_eq!(acc.finish(), "Hello world!");
    }

    #[test]
    fn ingestor_posts_transcript_and_memory_episode_and_deduplicates() {
        let calls: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
        let calls_bg = calls.clone();
        let sink: PostSink = Arc::new(move |path: &str, payload: &Value| {
            calls_bg
                .lock()
                .unwrap()
                .push((path.to_string(), payload.clone()));
            Ok(())
        });
        let tel = Arc::new(IngestTelemetry::default());
        let ingestor = ConversationIngestor::spawn_with_sink(sink, tel.clone());

        let turn = IngestTurn {
            ctx: IngestTurnContext {
                session_id: Some("sess-8001-demo".into()),
                model: "qwen4-35b-a3b".into(),
                messages: vec![
                    json!({"role": "system", "content": "Be concise."}),
                    json!({"role": "user", "content": "Remember our deploy port is 8001."}),
                ],
                project: Some("smoothllm".into()),
                workspace: Some("smoothllm".into()),
                cwd: Some("/home/virant/dev/smoothllm".into()),
            },
            assistant_reply: "<think>checking</think>Noted, port 8001 is aimee-native.".into(),
        };

        ingestor.enqueue(turn.clone());
        ingestor.enqueue(turn);

        // Wait briefly for the background worker to drain both items.
        for _ in 0..50 {
            if tel.deduplicated.load(Ordering::Relaxed) >= 1
                && tel.memories_ok.load(Ordering::Relaxed) >= 1
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        assert_eq!(tel.turns_enqueued.load(Ordering::Relaxed), 2);
        assert_eq!(tel.transcripts_ok.load(Ordering::Relaxed), 1);
        assert_eq!(tel.memories_ok.load(Ordering::Relaxed), 1);
        assert_eq!(tel.deduplicated.load(Ordering::Relaxed), 1);

        let recorded = calls.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].0, "/v1/sessions/record_transcript");
        assert_eq!(recorded[0].1["session_id"], "sess-8001-demo");
        assert!(recorded[0].1.get("client_type").is_none());
        assert!(recorded[0].1.get("provider").is_none());
        let msgs = recorded[0].1["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2, "system messages must be filtered out of observation envelopes");
        assert_eq!(msgs[0]["type"], "user");
        assert_eq!(msgs[0]["sessionId"], "sess-8001-demo");
        assert_eq!(msgs[0]["message"]["role"], "user");
        assert_eq!(msgs[1]["type"], "assistant");
        assert_eq!(msgs[1]["sessionId"], "sess-8001-demo");
        assert_eq!(msgs[1]["message"]["role"], "assistant");
        assert_eq!(
            msgs[1]["message"]["content"],
            "Noted, port 8001 is aimee-native."
        );

        assert_eq!(recorded[1].0, "/v1/memory/store");
        assert_eq!(recorded[1].1["store"], "user");
        assert_eq!(recorded[1].1["tier"], "L0");
        assert_eq!(recorded[1].1["kind"], "episode");
        assert_eq!(recorded[1].1["session_id"], "sess-8001-demo");
        assert_eq!(recorded[1].1["project"], "smoothllm");
        assert!(recorded[1].1.get("workspace").is_none());
        assert!(recorded[1].1.get("cwd").is_none());
        assert!(
            recorded[1].1["content"]
                .as_str()
                .unwrap()
                .contains("Noted, port 8001 is aimee-native.")
        );
    }
}
