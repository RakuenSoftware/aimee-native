//! Incremental OpenAI SSE streaming reader and raw-tool-call trigger holdback
//! for multi-hop hybrid CLI tool execution without buffering the final answer.

use crate::native_tools::{CallWireFormat, DIALECT_SPECS};
use anyhow::{Context, Result, bail};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

const KEEPALIVE_FRAME: &[u8] = b": keepalive\n\n";
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(250);
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const UPSTREAM_WRITE_TIMEOUT: Duration = Duration::from_secs(60);

/// `io::Read` adapter backed by an `mpsc::Receiver<Vec<u8>>` so `tiny_http`
/// flushes each SSE frame immediately over HTTP/1.1 chunked encoding.
///
/// When configured with `with_keepalive`, periodically emits standard SSE
/// comment keepalives (`: keepalive\n\n`) while waiting on long upstream
/// prefills. That keeps intermediate proxies alive AND forces `tiny_http` to
/// write to the client socket so a disconnected peer (`CLOSE-WAIT`) triggers
/// an immediate `Drop`, flipping `cancel` to abort the upstream prefill.
pub struct ChannelReader {
    rx: Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
    keepalive: Option<Duration>,
    cancel: Option<Arc<AtomicBool>>,
}

impl ChannelReader {
    pub fn new(rx: Receiver<Vec<u8>>) -> Self {
        Self {
            rx,
            buf: Vec::new(),
            pos: 0,
            keepalive: None,
            cancel: None,
        }
    }

    pub fn with_keepalive(
        rx: Receiver<Vec<u8>>,
        interval: Duration,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        Self {
            rx,
            buf: Vec::new(),
            pos: 0,
            keepalive: Some(interval),
            cancel: Some(cancel),
        }
    }
}

impl Drop for ChannelReader {
    fn drop(&mut self) {
        if let Some(ref cancel) = self.cancel {
            cancel.store(true, Ordering::Release);
        }
    }
}

impl Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            if self.pos < self.buf.len() {
                let n = out.len().min(self.buf.len() - self.pos);
                out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
                self.pos += n;
                return Ok(n);
            }
            match self.keepalive {
                Some(interval) => match self.rx.recv_timeout(interval) {
                    Ok(chunk) if chunk.is_empty() => continue,
                    Ok(chunk) => {
                        self.buf = chunk;
                        self.pos = 0;
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        self.buf = KEEPALIVE_FRAME.to_vec();
                        self.pos = 0;
                    }
                    Err(RecvTimeoutError::Disconnected) => return Ok(0),
                },
                None => match self.rx.recv() {
                    Ok(chunk) if chunk.is_empty() => continue,
                    Ok(chunk) => {
                        self.buf = chunk;
                        self.pos = 0;
                    }
                    Err(_) => return Ok(0),
                },
            }
        }
    }
}

/// Upstream HTTP response whose body reader can be aborted mid-prefill when the
/// downstream client disconnects.
pub struct CancellableHttpResponse {
    pub status: u16,
    pub content_type: String,
    pub body: Box<dyn Read + Send>,
}

impl CancellableHttpResponse {
    pub fn is_event_stream(&self) -> bool {
        self.content_type
            .to_ascii_lowercase()
            .contains("text/event-stream")
    }

    pub fn read_all_bytes(mut self) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        self.body.read_to_end(&mut out)?;
        Ok(out)
    }
}

struct CancellableTcpReader {
    stream: TcpStream,
    cancel: Arc<AtomicBool>,
    deadline: Instant,
}

impl Read for CancellableTcpReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            if self.cancel.load(Ordering::Acquire) {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "downstream client disconnected",
                ));
            }
            if Instant::now() >= self.deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "upstream response timed out",
                ));
            }
            match self.stream.read(buf) {
                Ok(n) => return Ok(n),
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut
                        || e.kind() == io::ErrorKind::Interrupted =>
                {
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
    }
}

/// Incremental HTTP/1.1 `Transfer-Encoding: chunked` decoder.
struct ChunkedBodyReader<R: BufRead> {
    inner: R,
    remaining: usize,
    eof: bool,
}

impl<R: BufRead> ChunkedBodyReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            remaining: 0,
            eof: false,
        }
    }

    fn read_next_chunk_size(&mut self) -> io::Result<usize> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.inner.read_line(&mut line)?;
            if n == 0 {
                return Ok(0);
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let hex_part = trimmed.split(';').next().unwrap_or("").trim();
            return usize::from_str_radix(hex_part, 16).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid HTTP chunk size: {trimmed:?}"),
                )
            });
        }
    }
}

impl<R: BufRead> Read for ChunkedBodyReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.eof || out.is_empty() {
            return Ok(0);
        }
        if self.remaining == 0 {
            let size = self.read_next_chunk_size()?;
            if size == 0 {
                self.eof = true;
                return Ok(0);
            }
            self.remaining = size;
        }
        let to_read = out.len().min(self.remaining);
        let n = self.inner.read(&mut out[..to_read])?;
        if n == 0 {
            self.eof = true;
            return Ok(0);
        }
        self.remaining -= n;
        if self.remaining == 0 {
            // Consume trailing CRLF after the chunk payload.
            let mut crlf = String::new();
            let _ = self.inner.read_line(&mut crlf)?;
        }
        Ok(n)
    }
}

fn parse_plain_http_url(url: &str) -> Option<(String, u16, String, String)> {
    let rest = url.strip_prefix("http://")?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    let (host, port) = if let Some(bracket_end) = authority.find(']') {
        if !authority.starts_with('[') {
            return None;
        }
        let host = &authority[1..bracket_end];
        let after = &authority[bracket_end + 1..];
        let port = if let Some(p) = after.strip_prefix(':') {
            p.parse::<u16>().ok()?
        } else if after.is_empty() {
            80
        } else {
            return None;
        };
        (host.to_string(), port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        (h.to_string(), p.parse::<u16>().ok()?)
    } else {
        (authority.to_string(), 80)
    };
    if host.is_empty() {
        return None;
    }
    Some((host, port, authority.to_string(), path.to_string()))
}

/// Issue a JSON `POST` to `url` with cooperative cancellation for plain HTTP
/// upstreams (closing the upstream TCP socket within `<= 250ms` when `cancel`
/// flips true). Falls back to `reqwest` for HTTPS or exotic URLs.
pub fn post_json_cancellable(
    http: &Client,
    url: &str,
    payload: &[u8],
    cancel: Arc<AtomicBool>,
    total_timeout: Duration,
) -> Result<CancellableHttpResponse> {
    if cancel.load(Ordering::Acquire) {
        bail!("downstream client disconnected before upstream POST");
    }
    if let Some((host, port, host_header, path)) = parse_plain_http_url(url) {
        let addr = if let Ok(ip) = host.parse::<std::net::IpAddr>() {
            std::net::SocketAddr::new(ip, port)
        } else {
            let mut addrs = (host.as_str(), port)
                .to_socket_addrs()
                .with_context(|| format!("failed to resolve upstream {host}:{port}"))?;
            addrs
                .next()
                .with_context(|| format!("no addresses resolved for {host}:{port}"))?
        };
        let mut stream = TcpStream::connect_timeout(&addr, UPSTREAM_CONNECT_TIMEOUT)
            .with_context(|| format!("failed to connect to upstream {addr}"))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_write_timeout(Some(UPSTREAM_WRITE_TIMEOUT));
        let _ = stream.set_read_timeout(Some(CANCEL_POLL_INTERVAL));

        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: {host_header}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        let mut wire = Vec::with_capacity(head.len() + payload.len());
        wire.extend_from_slice(head.as_bytes());
        wire.extend_from_slice(payload);
        stream.write_all(&wire)?;
        stream.flush()?;

        let deadline = Instant::now() + total_timeout;
        let mut reader = BufReader::with_capacity(16 * 1024, CancellableTcpReader {
            stream,
            cancel,
            deadline,
        });

        let mut status_line = String::new();
        if reader.read_line(&mut status_line)? == 0 {
            bail!("upstream closed connection before status line");
        }
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .with_context(|| format!("malformed upstream HTTP status line: {status_line:?}"))?;

        let mut content_type = "application/json".to_string();
        let mut chunked = false;
        let mut content_length: Option<u64> = None;
        let mut header_line = String::new();
        loop {
            header_line.clear();
            let n = reader.read_line(&mut header_line)?;
            if n == 0 || header_line == "\r\n" || header_line == "\n" {
                break;
            }
            if let Some((k, v)) = header_line.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                if key.eq_ignore_ascii_case("content-type") && !val.is_empty() {
                    content_type = val.to_string();
                } else if key.eq_ignore_ascii_case("transfer-encoding")
                    && val.to_ascii_lowercase().contains("chunked")
                {
                    chunked = true;
                } else if key.eq_ignore_ascii_case("content-length")
                    && let Ok(len) = val.parse::<u64>()
                {
                    content_length = Some(len);
                }
            }
        }

        let body: Box<dyn Read + Send> = if chunked {
            Box::new(ChunkedBodyReader::new(reader))
        } else if let Some(len) = content_length {
            Box::new(reader.take(len))
        } else {
            Box::new(reader)
        };
        return Ok(CancellableHttpResponse {
            status,
            content_type,
            body,
        });
    }

    let resp = http
        .post(url)
        .header("Content-Type", "application/json")
        .body(payload.to_vec())
        .send()?;
    let status = resp.status().as_u16();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    Ok(CancellableHttpResponse {
        status,
        content_type,
        body: Box::new(resp),
    })
}

/// Collect all non-empty raw tool-call trigger strings declared across `DIALECT_SPECS`.
fn dialect_raw_triggers() -> Vec<&'static str> {
    let mut triggers = Vec::new();
    for spec in DIALECT_SPECS {
        if !spec.grammar_trigger.is_empty() && !triggers.contains(&spec.grammar_trigger) {
            triggers.push(spec.grammar_trigger);
        }
        match spec.wire {
            CallWireFormat::TaggedParams {
                outer_open,
                invoke_open,
                ..
            } => {
                for t in [outer_open, invoke_open] {
                    if !t.is_empty() && !triggers.contains(&t) {
                        triggers.push(t);
                    }
                }
            }
            CallWireFormat::PrefixedJson { prefix, .. } => {
                if !prefix.is_empty() && !triggers.contains(&prefix) {
                    triggers.push(prefix);
                }
            }
            CallWireFormat::PrefixedEnvelopeJson {
                render_prefix,
                parse_prefix,
                ..
            } => {
                for t in [render_prefix, parse_prefix] {
                    if !t.is_empty() && !triggers.contains(&t) {
                        triggers.push(t);
                    }
                }
            }
            CallWireFormat::MiniMaxXml {
                outer_open,
                invoke_open,
                ..
            } => {
                for t in [outer_open, invoke_open] {
                    if !t.is_empty() && !triggers.contains(&t) {
                        triggers.push(t);
                    }
                }
            }
            CallWireFormat::GlmArgKeyValue { open_invoke, .. } => {
                if !open_invoke.is_empty() && !triggers.contains(&open_invoke) {
                    triggers.push(open_invoke);
                }
            }
        }
    }
    triggers
}

/// Byte offset into `s` where the longest suffix that is a strict prefix of
/// any trigger begins (or `s.len()` if no suffix matches a trigger prefix).
fn suffix_trigger_start(s: &str, triggers: &[&str]) -> usize {
    let max_len = triggers.iter().map(|t| t.len()).max().unwrap_or(0);
    if max_len <= 1 || s.is_empty() {
        return s.len();
    }
    let search_from = s.len().saturating_sub(max_len - 1);
    for (idx, _) in s.char_indices() {
        if idx < search_from {
            continue;
        }
        let tail = &s[idx..];
        if triggers.iter().any(|t| t.starts_with(tail) && tail.len() < t.len()) {
            return idx;
        }
    }
    s.len()
}

/// Incremental trigger-aware content filter.
///
/// Flushes safe prose immediately while holding back at most an incomplete
/// trailing prefix of any dialect's raw tool-call trigger. Once a full trigger
/// is detected, all subsequent content for the hop is held so raw `aimee_cli`
/// markup never leaks to a streaming client.
pub struct TriggerFilter {
    triggers: Vec<&'static str>,
    pending: String,
    triggered: bool,
}

impl Default for TriggerFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl TriggerFilter {
    pub fn new() -> Self {
        Self {
            triggers: dialect_raw_triggers(),
            pending: String::new(),
            triggered: false,
        }
    }

    pub fn push(&mut self, piece: &str) -> String {
        if piece.is_empty() {
            return String::new();
        }
        self.pending.push_str(piece);
        if self.triggered {
            return String::new();
        }
        if let Some(first_pos) = self
            .triggers
            .iter()
            .filter_map(|t| self.pending.find(t))
            .min()
        {
            let safe = self.pending[..first_pos].to_string();
            self.pending.drain(..first_pos);
            self.triggered = true;
            return safe;
        }
        let hold_from = suffix_trigger_start(&self.pending, &self.triggers);
        if hold_from == 0 {
            return String::new();
        }
        let safe = self.pending[..hold_from].to_string();
        self.pending.drain(..hold_from);
        safe
    }

    pub fn take_pending(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

#[derive(Default)]
struct AccumulatedToolCall {
    id: String,
    kind: String,
    name: String,
    arguments: String,
}

/// Reconstructed result of consuming one upstream SSE hop.
pub struct SseHopOutcome {
    pub id: String,
    pub model: String,
    pub created: u64,
    pub finish_reason: String,
    pub completion: Value,
    pub held_content: String,
    pub has_structured_tool_calls: bool,
}

fn send_sse_chunk(
    tx: &Sender<Vec<u8>>,
    id: &str,
    model: &str,
    created: u64,
    delta: Value,
    finish_reason: Value,
) -> bool {
    let chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }]
    });
    tx.send(format!("data: {chunk}\n\n").into_bytes()).is_ok()
}

pub fn send_sse_done(tx: &Sender<Vec<u8>>) {
    let _ = tx.send(b"data: [DONE]\n\n".to_vec());
}

/// Flush any held content or structured tool calls (for final answers or
/// passthrough tool batches) and terminate the SSE stream with `[DONE]`.
pub fn finish_sse_stream(
    tx: &Sender<Vec<u8>>,
    outcome: &SseHopOutcome,
    emitted_role: &mut bool,
) {
    let mut delta = serde_json::Map::new();
    if !*emitted_role {
        delta.insert("role".into(), json!("assistant"));
        *emitted_role = true;
    }
    if !outcome.held_content.is_empty() {
        delta.insert("content".into(), Value::String(outcome.held_content.clone()));
    }
    if outcome.has_structured_tool_calls
        && let Some(tcs) = outcome
            .completion
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("tool_calls"))
            .cloned()
    {
        delta.insert("tool_calls".into(), tcs);
    }
    if !delta.is_empty() {
        send_sse_chunk(
            tx,
            &outcome.id,
            &outcome.model,
            outcome.created,
            Value::Object(delta),
            Value::Null,
        );
    }
    send_sse_chunk(
        tx,
        &outcome.id,
        &outcome.model,
        outcome.created,
        json!({}),
        Value::String(outcome.finish_reason.clone()),
    );
    send_sse_done(tx);
}

/// Consume one upstream OpenAI SSE stream, forwarding safe content and reasoning
/// deltas immediately to `tx` while holding back raw tool-call triggers and
/// structured `tool_calls` deltas until hop completion.
pub fn consume_sse_hop<R: Read>(
    reader: R,
    fallback_model: &str,
    tx: &Sender<Vec<u8>>,
    emitted_role: &mut bool,
) -> io::Result<SseHopOutcome> {
    let mut buf_reader = BufReader::new(reader);
    let mut line = String::new();
    let mut id = "chatcmpl-aimee-native".to_string();
    let mut model = fallback_model.to_string();
    let mut created = 0u64;
    let mut finish_reason = "stop".to_string();
    let mut full_content = String::new();
    let mut filter = TriggerFilter::new();
    let mut tool_calls: BTreeMap<usize, AccumulatedToolCall> = BTreeMap::new();

    loop {
        line.clear();
        if buf_reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() {
            continue;
        }
        if data == "[DONE]" {
            break;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        if let Some(s) = chunk.get("id").and_then(Value::as_str) {
            id = s.to_string();
        }
        if let Some(s) = chunk.get("model").and_then(Value::as_str) {
            model = s.to_string();
        }
        if let Some(n) = chunk.get("created").and_then(Value::as_u64) {
            created = n;
        }
        let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        else {
            continue;
        };
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            finish_reason = fr.to_string();
        }
        let Some(delta) = choice.get("delta") else {
            continue;
        };

        // Accumulate structured OpenAI tool_calls deltas without flushing yet.
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for (fallback_idx, tc) in tcs.iter().enumerate() {
                let idx = tc
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(fallback_idx);
                let entry = tool_calls.entry(idx).or_default();
                if let Some(tc_id) = tc.get("id").and_then(Value::as_str)
                    && !tc_id.is_empty()
                {
                    entry.id = tc_id.to_string();
                }
                if let Some(kind) = tc.get("type").and_then(Value::as_str)
                    && !kind.is_empty()
                {
                    entry.kind = kind.to_string();
                }
                if let Some(func) = tc.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        entry.name.push_str(name);
                    }
                    if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                        entry.arguments.push_str(args);
                    }
                }
            }
        }

        let mut forward = serde_json::Map::new();
        for reasoning_key in ["reasoning_content", "reasoning"] {
            if let Some(r) = delta.get(reasoning_key).and_then(Value::as_str)
                && !r.is_empty()
            {
                forward.insert(reasoning_key.into(), Value::String(r.to_string()));
            }
        }
        if let Some(piece) = delta.get("content").and_then(Value::as_str)
            && !piece.is_empty()
        {
            full_content.push_str(piece);
            let safe = filter.push(piece);
            if !safe.is_empty() && tool_calls.is_empty() {
                forward.insert("content".into(), Value::String(safe));
            }
        }

        if !forward.is_empty() {
            if !*emitted_role {
                forward.insert("role".into(), json!("assistant"));
                *emitted_role = true;
            }
            if !send_sse_chunk(tx, &id, &model, created, Value::Object(forward), Value::Null) {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "downstream SSE client disconnected",
                ));
            }
        }
    }

    let mut message = serde_json::Map::new();
    message.insert("role".into(), json!("assistant"));
    if !full_content.is_empty() {
        message.insert("content".into(), Value::String(full_content));
    } else {
        message.insert("content".into(), Value::Null);
    }

    let has_structured_tool_calls = !tool_calls.is_empty();
    if has_structured_tool_calls {
        let tc_array: Vec<Value> = tool_calls
            .into_iter()
            .map(|(idx, tc)| {
                json!({
                    "index": idx,
                    "id": if tc.id.is_empty() { format!("call_aimee_{idx}") } else { tc.id },
                    "type": if tc.kind.is_empty() { "function".to_string() } else { tc.kind },
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                })
            })
            .collect();
        message.insert("tool_calls".into(), Value::Array(tc_array));
    }

    let completion = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": finish_reason,
        }]
    });

    Ok(SseHopOutcome {
        id,
        model,
        created,
        finish_reason,
        completion,
        held_content: filter.take_pending(),
        has_structured_tool_calls,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::sync::mpsc;

    #[test]
    fn trigger_filter_streams_prose_and_holds_split_tool_triggers() {
        let mut f = TriggerFilter::new();
        // Normal prose with `<` that is NOT a tool trigger flushes immediately.
        assert_eq!(f.push("x < y and "), "x < y and ");
        // Partial trigger prefix at tail is held until disambiguated.
        assert_eq!(f.push("next <tool"), "next ");
        assert_eq!(f.push("_box> ok"), "<tool_box> ok");

        // Split real trigger holds tool markup without leaking it.
        let mut f2 = TriggerFilter::new();
        assert_eq!(f2.push("Checking <tool"), "Checking ");
        assert_eq!(f2.push("_call><function=aimee_cli>"), "");
        assert_eq!(f2.push("<parameter=command>index find</parameter></function></tool_call>"), "");
        let held = f2.take_pending();
        assert!(held.starts_with("<tool_call>"));
        assert!(held.ends_with("</tool_call>"));

        // Split DeepSeek DSML trigger holds markup cleanly without leaking.
        let mut f3 = TriggerFilter::new();
        assert_eq!(f3.push("Inspecting <｜DSML"), "Inspecting ");
        assert_eq!(
            f3.push("｜function_calls><｜DSML｜invoke name=\"aimee_cli\">"),
            ""
        );
        assert_eq!(
            f3.push("<｜DSML｜parameter name=\"command\" string=\"true\">index find</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"),
            ""
        );
        let held_dsml = f3.take_pending();
        assert!(held_dsml.starts_with("<｜DSML｜function_calls>"));
        assert!(held_dsml.ends_with("</｜DSML｜function_calls>"));

        // Split MiniMax M3.1/M4 trigger holds markup cleanly without leaking.
        let mut f4 = TriggerFilter::new();
        assert_eq!(f4.push("Calling ]<]minimax"), "Calling ");
        assert_eq!(
            f4.push("[>[<tool_call>]<]minimax[>[<invoke name=\"aimee_cli\">]<]minimax[>[<command>index find]<]minimax[>[</command>]<]minimax[>[</invoke>]<]minimax[>[</tool_call>"),
            ""
        );
        let held_mm = f4.take_pending();
        assert!(held_mm.starts_with("]<]minimax[>[<tool_call>"));
        assert!(held_mm.ends_with("]<]minimax[>[</tool_call>"));
    }

    #[test]
    fn consume_sse_hop_streams_plain_chunks_live_and_reconstructs_structured_tool_calls() {
        let plain_sse = concat!(
            "data: {\"id\":\"c1\",\"model\":\"qwen4\",\"created\":1,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello \"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"qwen4\",\"created\":1,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world!\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"qwen4\",\"created\":1,\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let (tx, rx) = mpsc::channel();
        let mut emitted_role = false;
        let outcome = consume_sse_hop(Cursor::new(plain_sse.as_bytes()), "qwen4", &tx, &mut emitted_role).unwrap();
        assert_eq!(outcome.completion["choices"][0]["message"]["content"], "Hello world!");
        assert!(outcome.held_content.is_empty());
        assert!(!outcome.has_structured_tool_calls);
        // Both content chunks were emitted live before finish_sse_stream was called.
        let live: Vec<String> = rx.try_iter().map(|b| String::from_utf8(b).unwrap()).collect();
        assert_eq!(live.len(), 2);
        assert!(live[0].contains("\"Hello \""));
        assert!(live[1].contains("\"world!\""));

        // Structured tool_calls split across chunks are buffered and reconstructed cleanly.
        let tc_sse = concat!(
            "data: {\"id\":\"c2\",\"model\":\"qwen4\",\"created\":2,\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"aimee_cli\",\"arguments\":\"{\\\"command\\\":\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c2\",\"model\":\"qwen4\",\"created\":2,\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"index find\\\",\\\"args\\\":[\\\"foo\\\"]}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let (tx2, rx2) = mpsc::channel();
        let mut emitted_role2 = false;
        let out2 = consume_sse_hop(Cursor::new(tc_sse.as_bytes()), "qwen4", &tx2, &mut emitted_role2).unwrap();
        assert!(out2.has_structured_tool_calls);
        assert!(rx2.try_iter().next().is_none(), "tool_calls must not stream before classification");
        let tc = &out2.completion["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["id"], "call_1");
        assert_eq!(tc["function"]["name"], "aimee_cli");
        assert_eq!(tc["function"]["arguments"], "{\"command\":\"index find\",\"args\":[\"foo\"]}");
    }

    #[test]
    fn channel_reader_delivers_chunks_in_order() {
        let (tx, rx) = mpsc::channel();
        tx.send(b"hello ".to_vec()).unwrap();
        tx.send(b"world".to_vec()).unwrap();
        drop(tx);
        let mut reader = ChannelReader::new(rx);
        let mut out = String::new();
        reader.read_to_string(&mut out).unwrap();
        assert_eq!(out, "hello world");
    }

    #[test]
    fn channel_reader_emits_sse_keepalives_and_signals_cancel_on_drop() {
        let (_tx, rx) = mpsc::channel::<Vec<u8>>();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut reader = ChannelReader::with_keepalive(
            rx,
            Duration::from_millis(25),
            cancel.clone(),
        );
        let mut buf = [0u8; 64];
        let n = reader.read(&mut buf).unwrap();
        assert_eq!(&buf[..n], b": keepalive\n\n");
        assert!(!cancel.load(Ordering::Acquire));
        drop(reader);
        assert!(cancel.load(Ordering::Acquire));
    }

    #[test]
    fn chunked_body_reader_decodes_multi_chunk_stream_with_extensions() {
        let wire = b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let mut reader = ChunkedBodyReader::new(Cursor::new(&wire[..]));
        let mut out = String::new();
        reader.read_to_string(&mut out).unwrap();
        assert_eq!(out, "hello world");
    }

    #[test]
    fn post_json_cancellable_aborts_stalled_upstream_when_cancel_flips() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let upstream_closed = Arc::new(AtomicBool::new(false));
        let closed_bg = upstream_closed.clone();
        let server_thread = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let _ = sock.set_read_timeout(Some(Duration::from_secs(3)));
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf);
            let _ = sock.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
            );
            let _ = sock.flush();
            // Simulate long prefill: drain any remaining request body bytes and
            // wait until the client closes the TCP socket.
            let mut probe = [0u8; 64];
            loop {
                match sock.read(&mut probe) {
                    Ok(0) => {
                        closed_bg.store(true, Ordering::Release);
                        break;
                    }
                    Ok(_) => continue,
                    Err(_) => {
                        closed_bg.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        });

        let cancel = Arc::new(AtomicBool::new(false));
        let client = Client::builder().timeout(Duration::from_secs(5)).build().unwrap();
        let mut resp = post_json_cancellable(
            &client,
            &format!("http://{addr}/v1/chat/completions"),
            br#"{"stream":true}"#,
            cancel.clone(),
            Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!(resp.status, 200);
        assert!(resp.is_event_stream());

        let cancel_trigger = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(80));
            cancel_trigger.store(true, Ordering::Release);
        });

        let mut buf = [0u8; 64];
        let err = resp.body.read(&mut buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
        drop(resp);
        server_thread.join().unwrap();
        assert!(
            upstream_closed.load(Ordering::Acquire),
            "upstream TCP connection must close immediately on cancel"
        );
    }
}
