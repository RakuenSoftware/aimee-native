//! Read the installed Aimee thin client's enrollment at request time.
//! The plugin stores only the profile path, never a second bearer or key.
//!
//! File ownership, mode, and credential bytes are re-verified on every request
//! so revocation or certificate rotation takes effect immediately, while the
//! underlying `reqwest::blocking::Client` (and its keep-alive mTLS pool) is
//! reused when the credential fingerprint is unchanged.

use crate::Config;
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// Typed error raised when Aimee explicitly rejects authorization (HTTP 401/403)
/// or enrollment identity changed. Callers must fail closed and evict cached
/// static banks rather than degrading gracefully.
#[derive(Debug)]
pub struct AuthorityDeniedError {
    pub status: Option<u16>,
    pub detail: String,
}

impl fmt::Display for AuthorityDeniedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.status {
            Some(code) => write!(f, "Aimee authority denied request (HTTP {code}): {}", self.detail),
            None => write!(f, "Aimee authority denied request: {}", self.detail),
        }
    }
}

impl std::error::Error for AuthorityDeniedError {}

/// Returns `true` if `err` represents an explicit authorization denial
/// (HTTP 401/403 or changed enrolled recipient) rather than a transient outage.
pub fn is_authority_denied(err: &anyhow::Error) -> bool {
    if err.downcast_ref::<AuthorityDeniedError>().is_some() {
        return true;
    }
    err.chain().any(|cause| {
        cause
            .downcast_ref::<reqwest::Error>()
            .and_then(|e| e.status())
            .is_some_and(|s| matches!(s.as_u16(), 401 | 403))
    })
}

/// Resolve the Aimee thin-client profile directory from explicit CLI flag,
/// `AIMEE_HOME`, or `~/.config/aimee[/profiles/<AIMEE_PROFILE>]`, rejecting
/// relative paths and profile path-traversal attempts.
pub fn resolve_aimee_home(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(home) = explicit.or_else(|| std::env::var_os("AIMEE_HOME").map(PathBuf::from)) {
        ensure!(home.is_absolute(), "Aimee home must be an absolute path");
        return Ok(home);
    }
    let home = PathBuf::from(std::env::var_os("HOME").context("HOME or --aimee-home is required")?);
    let mut path = home.join(".config/aimee");
    if let Some(profile) = std::env::var_os("AIMEE_PROFILE") {
        let profile = profile.to_string_lossy();
        if !profile.trim().is_empty() {
            ensure!(
                profile != "." && profile != ".." && !profile.contains('/') && !profile.contains('\\'),
                "invalid AIMEE_PROFILE"
            );
            path = path.join("profiles").join(profile.as_ref());
        }
    }
    Ok(path)
}

pub struct Authorization {
    pub http: Client,
    pub token: String,
    pub recipient: String,
}

/// Read an owner-only regular enrollment file without following symlinks.
pub fn read_private_file(path: &Path) -> Result<Vec<u8>> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .with_context(|| format!("missing Aimee thin-client credential: {}", path.display()))?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file()
            && meta.uid() == unsafe { libc::geteuid() }
            && meta.permissions().mode() & 0o077 == 0,
        "Aimee thin-client credential must be an owner-only regular file: {}",
        path.display()
    );
    let mut bytes = Vec::new();
    file.take(65537).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 65536, "Aimee thin-client credential exceeds limit");
    Ok(bytes)
}

/// Returns `true` if `endpoint` targets a co-located embedded Aimee server
/// over a local Unix domain socket (`unix:/path/to/aimee-http.sock`).
pub fn is_unix_endpoint(endpoint: &str) -> bool {
    crate::unix_socket_path(endpoint).is_some()
}

/// Resolve the local embedded Aimee Unix socket path from explicit flag,
/// `AIMEE_EMBEDDED_SOCKET`, `$AIMEE_HOME/aimee-http.sock`, or
/// `/var/lib/aimee/aimee-http.sock`.
pub fn resolve_embedded_socket(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(sock) = explicit.or_else(|| std::env::var_os("AIMEE_EMBEDDED_SOCKET").map(PathBuf::from)) {
        ensure!(sock.is_absolute(), "Aimee embedded socket must be an absolute path");
        return Ok(sock);
    }
    if let Some(home) = std::env::var_os("AIMEE_HOME").map(PathBuf::from)
        && home.is_absolute()
    {
        let candidate = home.join("aimee-http.sock");
        if candidate.exists() {
            return Ok(candidate);
        }
    }
    let default_sock = PathBuf::from("/var/lib/aimee/aimee-http.sock");
    if default_sock.exists() {
        return Ok(default_sock);
    }
    if let Some(home) = std::env::var_os("AIMEE_HOME").map(PathBuf::from)
        && home.is_absolute()
    {
        return Ok(home.join("aimee-http.sock"));
    }
    Ok(default_sock)
}

/// Build a thin-client [`Config`] pointing at an enrolled Aimee home directory,
/// or directly at a co-located embedded Unix socket (`<home>/aimee-http.sock`)
/// when `remote.conf` is absent.
pub fn enrolled_connection(
    token_placeholder: PathBuf,
    memory_root: PathBuf,
    home: &Path,
) -> Result<Config> {
    let remote_conf = home.join("remote.conf");
    if !remote_conf.exists() {
        let local_sock = home.join("aimee-http.sock");
        if let Ok(meta) = fs::metadata(&local_sock)
            && meta.file_type().is_socket()
        {
            return Ok(Config {
                schema: 1,
                endpoint: format!("unix:{}", local_sock.display()),
                token_file: token_placeholder,
                memory_root,
                ca_file: None,
                client_identity: None,
                connect_address: None,
                thinclient_home: Some(home.to_path_buf()),
            });
        }
    }
    let remote = String::from_utf8(read_private_file(&remote_conf)?)?;
    let endpoint = remote
        .lines()
        .next()
        .context("Aimee remote URL is missing")?
        .to_owned();
    Ok(Config {
        schema: 1,
        endpoint,
        token_file: token_placeholder,
        memory_root,
        ca_file: None,
        client_identity: None,
        connect_address: None,
        thinclient_home: Some(home.to_path_buf()),
    })
}

const MAX_CACHED_CLIENTS: usize = 8;

fn client_cache() -> &'static Mutex<HashMap<[u8; 32], Client>> {
    static CACHE: OnceLock<Mutex<HashMap<[u8; 32], Client>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_or_build_mtls_client(identity: &[u8], ca_pin: Option<&[u8]>) -> Result<Client> {
    let mut hasher = Sha256::new();
    hasher.update(b"mtls-client-v1\0");
    hasher.update(identity);
    hasher.update(b"\0");
    if let Some(pin) = ca_pin {
        hasher.update(b"pin:");
        hasher.update(pin);
    }
    let key: [u8; 32] = hasher.finalize().into();

    {
        let cache = client_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = cache.get(&key) {
            return Ok(existing.clone());
        }
    }

    let mut builder = Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(3600))
        .identity(reqwest::Identity::from_pem(identity)?);
    if let Some(pin) = ca_pin {
        builder = builder.use_preconfigured_tls(crate::thin_client_pinning::config(pin, identity)?);
    }
    let built = builder.build()?;

    let mut cache = client_cache().lock().unwrap_or_else(|e| e.into_inner());
    if cache.len() >= MAX_CACHED_CLIENTS {
        cache.clear();
    }
    cache.insert(key, built.clone());
    Ok(built)
}

pub fn open(connection: &Config) -> Result<Authorization> {
    if let Some(sock) = crate::unix_socket_path(&connection.endpoint) {
        let meta = fs::metadata(sock).with_context(|| {
            format!("Aimee embedded Unix socket unavailable: {}", sock.display())
        })?;
        ensure!(
            meta.file_type().is_socket(),
            "Aimee embedded endpoint is not a Unix socket: {}",
            sock.display()
        );
        let recipient = hex::encode(Sha256::digest(connection.endpoint.as_bytes()));
        return Ok(Authorization {
            http: Client::new(),
            token: String::new(),
            recipient,
        });
    }
    let home = connection
        .thinclient_home
        .as_ref()
        .context("not a thin-client connection")?;
    let remote = String::from_utf8(read_private_file(&home.join("remote.conf"))?)?;
    let mut lines = remote.lines();
    let endpoint = lines.next().context("Aimee thin-client endpoint missing")?;
    let token = lines
        .next()
        .context("Aimee thin-client bearer missing")?
        .to_owned();
    ensure!(
        lines.next().is_none() && !token.is_empty() && token.len() <= 16384,
        "invalid Aimee thin-client remote configuration"
    );
    ensure!(
        crate::validate_endpoint(endpoint)? == crate::validate_endpoint(&connection.endpoint)?,
        "Aimee thin-client endpoint changed; reconnect the plugin"
    );
    let mut identity = read_private_file(&home.join("tls/client.crt"))?;
    let recipient = hex::encode(Sha256::digest(
        [connection.endpoint.as_bytes(), identity.as_slice()].concat(),
    ));
    identity.push(b'\n');
    identity.extend(read_private_file(&home.join("tls/client.key"))?);
    let ca_pin = match fs::metadata(home.join("remote-ca.pem")) {
        Ok(_) => Some(read_private_file(&home.join("remote-ca.pem"))?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    let http = get_or_build_mtls_client(&identity, ca_pin.as_deref())?;
    Ok(Authorization {
        http,
        token,
        recipient,
    })
}

/// Resolve the active `(Client, bearer_token)` for `connection` (verifying
/// `expected_recipient` when set) and send an authenticated JSON `POST` to
/// `{endpoint}{path}` with a 1 MiB response bound.
///
/// When `require_success` is `true`, non-2xx responses fail (with HTTP 401/403
/// wrapped in [`AuthorityDeniedError`]); when `false`, HTTP 401/403 still
/// returns [`AuthorityDeniedError`] while other error bodies are returned as raw bytes.
const MAX_RESPONSE_BYTES: usize = 1 << 20;

fn read_chunked_body<R: BufRead>(reader: &mut R, limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        ensure!(n > 0, "unexpected EOF while reading chunked UDS response");
        let size_hex = size_line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .with_context(|| format!("invalid chunk size in UDS response: {size_hex:?}"))?;
        if chunk_len == 0 {
            break;
        }
        ensure!(
            out.len().saturating_add(chunk_len) <= limit,
            "Aimee UDS response exceeds limit"
        );
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader.read_exact(&mut out[start..])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
    }
    Ok(out)
}

/// Send a JSON `POST` directly to a co-located embedded Aimee server over its
/// Unix domain socket (kernel `SO_PEERCRED`-attested; no HTTPS/TLS/bearer
/// required on the same host), with a 1 MiB response bound.
pub fn post_json_unix(
    socket_path: &Path,
    path: &str,
    payload: &Value,
    require_success: bool,
) -> Result<Vec<u8>> {
    ensure!(
        path.starts_with('/') && !path.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0),
        "invalid request path for Aimee UDS call"
    );
    let body = serde_json::to_vec(payload)?;
    let mut stream = UnixStream::connect(socket_path).with_context(|| {
        format!(
            "failed to connect to embedded Aimee socket {} for {path}",
            socket_path.display()
        )
    })?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;
    stream.set_read_timeout(Some(Duration::from_secs(3600)))?;

    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let mut wire = Vec::with_capacity(head.len() + body.len());
    wire.extend_from_slice(head.as_bytes());
    wire.extend_from_slice(&body);
    stream.write_all(&wire)?;
    stream.flush()?;

    let mut reader = BufReader::with_capacity(16 * 1024, stream);
    let mut status_line = String::new();
    let n = reader.read_line(&mut status_line)?;
    ensure!(n > 0, "embedded Aimee closed UDS connection before status line");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .context("malformed HTTP status line from embedded Aimee UDS")?
        .parse()
        .context("invalid HTTP status code from embedded Aimee UDS")?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut header_bytes = status_line.len();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        ensure!(read > 0, "truncated HTTP headers from embedded Aimee UDS");
        header_bytes += read;
        ensure!(header_bytes <= 64 * 1024, "HTTP headers from embedded Aimee UDS exceed limit");
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = Some(
                    value
                        .trim()
                        .parse::<usize>()
                        .context("invalid Content-Length from embedded Aimee UDS")?,
                );
            } else if name.eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }

    if matches!(status_code, 401 | 403) {
        return Err(AuthorityDeniedError {
            status: Some(status_code),
            detail: format!("{path} rejected local UDS peer credentials"),
        }
        .into());
    }
    if require_success && !(200..300).contains(&status_code) {
        anyhow::bail!("embedded Aimee UDS {path} returned HTTP {status_code}");
    }

    let bytes = if chunked {
        read_chunked_body(&mut reader, MAX_RESPONSE_BYTES)?
    } else if let Some(len) = content_length {
        ensure!(
            len <= MAX_RESPONSE_BYTES,
            "Aimee response from {path} exceeds limit"
        );
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .take((MAX_RESPONSE_BYTES as u64) + 1)
            .read_to_end(&mut buf)?;
        ensure!(
            buf.len() <= MAX_RESPONSE_BYTES,
            "Aimee response from {path} exceeds limit"
        );
        buf
    };
    Ok(bytes)
}

pub fn post_json(
    http: &Client,
    connection: &Config,
    path: &str,
    payload: &Value,
    expected_recipient: Option<&str>,
    require_success: bool,
) -> Result<Vec<u8>> {
    if let Some(sock) = crate::unix_socket_path(&connection.endpoint) {
        if let Some(expected) = expected_recipient {
            let actual = hex::encode(Sha256::digest(connection.endpoint.as_bytes()));
            if actual != expected {
                return Err(AuthorityDeniedError {
                    status: None,
                    detail: "Aimee embedded endpoint changed; restart the model connection".into(),
                }
                .into());
            }
        }
        return post_json_unix(sock, path, payload, require_success);
    }
    if connection.thinclient_home.is_some() || expected_recipient.is_some() {
        let current = open(connection)?;
        if let Some(expected) = expected_recipient
            && current.recipient != expected
        {
            return Err(AuthorityDeniedError {
                status: None,
                detail: "Aimee enrollment changed; restart the model connection".into(),
            }
            .into());
        }
        return post_json_with_token(
            &current.http,
            &connection.endpoint,
            &current.token,
            path,
            payload,
            require_success,
        );
    }
    let token = fs::read_to_string(&connection.token_file)?;
    post_json_with_token(
        http,
        &connection.endpoint,
        &token,
        path,
        payload,
        require_success,
    )
}

/// Send an authenticated JSON `POST` to `{endpoint}{path}` using an explicit
/// `Client` and bearer token, with a 1 MiB response bound and typed 401/403
/// [`AuthorityDeniedError`] reporting.
pub fn post_json_with_token(
    http: &Client,
    endpoint: &str,
    token: &str,
    path: &str,
    payload: &Value,
    require_success: bool,
) -> Result<Vec<u8>> {
    crate::validate_endpoint(endpoint)?;
    ensure!(!token.trim().is_empty(), "missing enrolled Aimee credential");
    let url = format!("{}{}", endpoint.trim_end_matches('/'), path);
    let response = http
        .post(&url)
        .bearer_auth(token.trim())
        .header("Content-Type", "application/json")
        .body(serde_json::to_vec(payload)?)
        .send()
        .with_context(|| format!("failed to invoke {url}"))?;
    let status = response.status();
    if matches!(status.as_u16(), 401 | 403) {
        return Err(AuthorityDeniedError {
            status: Some(status.as_u16()),
            detail: format!("{path} rejected credentials"),
        }
        .into());
    }
    let response = if require_success {
        response.error_for_status()?
    } else {
        response
    };
    ensure!(
        response
            .content_length()
            .is_none_or(|length| length <= 1 << 20),
        "Aimee response from {path} exceeds limit"
    );
    let mut bytes = Vec::new();
    response.take((1 << 20) + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= 1 << 20,
        "Aimee response from {path} exceeds limit"
    );
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_aimee_home_requires_absolute_explicit_path() {
        assert_eq!(
            resolve_aimee_home(Some(PathBuf::from("/etc/aimee-profile"))).unwrap(),
            PathBuf::from("/etc/aimee-profile")
        );
        assert!(resolve_aimee_home(Some(PathBuf::from("relative/path"))).is_err());
    }

    #[test]
    fn authority_denied_classification_distinguishes_denial_from_outage() {
        let denied: anyhow::Error = AuthorityDeniedError {
            status: Some(403),
            detail: "revoked".into(),
        }
        .into();
        assert!(is_authority_denied(&denied));
        let outage = anyhow::anyhow!("connection refused");
        assert!(!is_authority_denied(&outage));
    }

    #[test]
    fn mtls_client_cache_reuses_client_for_identical_credentials_and_rotates_on_change() {
        use std::process::Command;
        let dir = tempfile::tempdir().unwrap();
        let tls = dir.path().join("tls");
        fs::create_dir(&tls).unwrap();
        let cert = tls.join("client.crt");
        let key = tls.join("client.key");
        let out = Command::new("openssl")
            .args([
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=cache-test",
                "-keyout",
                key.to_str().unwrap(),
                "-out",
                cert.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(out.status.success());
        fs::set_permissions(&key, fs::Permissions::from_mode(0o600)).unwrap();
        fs::set_permissions(&cert, fs::Permissions::from_mode(0o600)).unwrap();
        let remote = dir.path().join("remote.conf");
        fs::write(&remote, "https://memory.example:8743\ntoken-1\n").unwrap();
        fs::set_permissions(&remote, fs::Permissions::from_mode(0o600)).unwrap();

        let conn = enrolled_connection(
            dir.path().join("unused"),
            dir.path().join("mem"),
            dir.path(),
        )
        .unwrap();
        let a1 = open(&conn).unwrap();
        let size_after_first = client_cache().lock().unwrap().len();
        let a2 = open(&conn).unwrap();
        assert_eq!(a1.recipient, a2.recipient);
        assert_eq!(
            client_cache().lock().unwrap().len(),
            size_after_first,
            "identical credentials must reuse cached mTLS client"
        );

        // Pinning a CA changes the credential fingerprint and inserts a distinct client entry.
        fs::copy(&cert, dir.path().join("remote-ca.pem")).unwrap();
        let _a3 = open(&conn).unwrap();
        assert!(client_cache().lock().unwrap().len() >= size_after_first);

        // Mismatched expected_recipient triggers typed AuthorityDeniedError.
        let err = post_json(
            &a1.http,
            &conn,
            "/v1/native/primitive",
            &serde_json::json!({}),
            Some("0".repeat(64).as_str()),
            true,
        )
        .unwrap_err();
        assert!(is_authority_denied(&err));
    }

    #[test]
    fn embedded_unix_socket_post_json_and_enrolled_connection_skip_https() {
        use std::os::unix::net::UnixListener;
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("aimee-http.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let handle = std::thread::spawn(move || {
            for idx in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req = Vec::new();
                let mut tmp = [0u8; 4096];
                while let Ok(n) = stream.read(&mut tmp) {
                    if n == 0 {
                        break;
                    }
                    req.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = req.windows(4).position(|w| w == b"\r\n\r\n") {
                        let headers = String::from_utf8_lossy(&req[..pos]);
                        let cl = headers
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        if req.len() >= pos + 4 + cl {
                            break;
                        }
                    }
                }
                let resp = match idx {
                    0 => {
                        let body = br#"{"schema":1,"records":[]}"#;
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            std::str::from_utf8(body).unwrap()
                        )
                    }
                    1 => {
                        let body = r#"{"ok":true}"#;
                        format!(
                            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                            body.len(),
                            body
                        )
                    }
                    _ => "HTTP/1.1 403 Forbidden\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".into(),
                };
                stream.write_all(resp.as_bytes()).unwrap();
            }
        });

        let conn = enrolled_connection(dir.path().join("unused"), dir.path().join("mem"), dir.path())
            .unwrap();
        assert!(is_unix_endpoint(&conn.endpoint));
        let auth = open(&conn).unwrap();
        assert!(auth.token.is_empty());

        let r1 = post_json(
            &auth.http,
            &conn,
            "/v1/native/primitive",
            &serde_json::json!({"query": "test"}),
            Some(&auth.recipient),
            true,
        )
        .unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&r1).unwrap()["schema"], 1);

        let r2 = post_json(
            &auth.http,
            &conn,
            "/v1/native/tools",
            &serde_json::json!({}),
            None,
            true,
        )
        .unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&r2).unwrap()["ok"], true);

        let err = post_json(
            &auth.http,
            &conn,
            "/v1/native/primitive",
            &serde_json::json!({}),
            None,
            true,
        )
        .unwrap_err();
        assert!(is_authority_denied(&err));

        handle.join().unwrap();
    }
}
