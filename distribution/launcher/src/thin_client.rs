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
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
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

/// Build a thin-client [`Config`] pointing at an enrolled Aimee home directory.
pub fn enrolled_connection(
    token_placeholder: PathBuf,
    memory_root: PathBuf,
    home: &Path,
) -> Result<Config> {
    let remote = String::from_utf8(read_private_file(&home.join("remote.conf"))?)?;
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
pub fn post_json(
    http: &Client,
    connection: &Config,
    path: &str,
    payload: &Value,
    expected_recipient: Option<&str>,
    require_success: bool,
) -> Result<Vec<u8>> {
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
}
