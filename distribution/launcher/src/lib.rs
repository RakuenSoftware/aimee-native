//! Installation/control plane only. Never called from native attention.
use anyhow::{Context, Result, ensure};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use std::os::unix::fs::{FileTypeExt, OpenOptionsExt, PermissionsExt};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

pub mod engine;
pub use engine::llamacpp;
pub use engine::radiance;
pub mod model_broker;
pub mod native_tools;
pub mod primitive;
pub mod runtime;
pub mod thin_client;
pub mod thin_client_pinning;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema: u32,
    pub endpoint: String,
    pub token_file: PathBuf,
    pub memory_root: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ca_file: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_identity: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connect_address: Option<std::net::SocketAddr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinclient_home: Option<PathBuf>,
}

pub fn component(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 96
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

pub fn private_dir(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    Ok(())
}

pub fn atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().context("missing parent")?;
    fs::create_dir_all(dir)?;
    let mut t = tempfile::NamedTempFile::new_in(dir)?;
    t.as_file()
        .set_permissions(fs::Permissions::from_mode(0o600))?;
    t.write_all(bytes)?;
    t.as_file().sync_all()?;
    t.persist(path).map_err(|e| e.error)?;
    File::open(dir)?.sync_all()?;
    Ok(())
}

fn lock(root: &Path) -> Result<File> {
    private_dir(root)?;
    let f = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .mode(0o600)
        .open(root.join(".install.lock"))?;
    f.try_lock_exclusive()
        .context("another aimee-native operation is active")?;
    Ok(f)
}

pub fn unix_socket_path(endpoint: &str) -> Option<&Path> {
    let raw = endpoint.strip_prefix("unix:")?;
    if raw.is_empty()
        || !raw.starts_with('/')
        || raw.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n')
    {
        return None;
    }
    let path = Path::new(raw);
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return None;
    }
    Some(path)
}

pub fn validate_unix_endpoint(endpoint: &str) -> Result<PathBuf> {
    let path = unix_socket_path(endpoint)
        .context("Aimee Unix endpoint must be unix:/absolute/path without '..'")?;
    Ok(path.to_path_buf())
}

pub fn connect_embedded(root: &Path, socket_path: &Path) -> Result<()> {
    ensure!(
        socket_path.is_absolute()
            && !socket_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir)),
        "Aimee embedded socket path must be absolute without '..'"
    );
    let meta = fs::metadata(socket_path).with_context(|| {
        format!(
            "Aimee embedded Unix socket not found: {}",
            socket_path.display()
        )
    })?;
    ensure!(
        meta.file_type().is_socket(),
        "Aimee embedded path is not a Unix socket: {}",
        socket_path.display()
    );
    let endpoint = format!("unix:{}", socket_path.display());
    let _guard = lock(root)?;
    let memory_root = root.join("memory");
    private_dir(&memory_root)?;
    let config = Config {
        schema: 1,
        endpoint,
        token_file: root.join("embedded-uds-managed"),
        memory_root,
        ca_file: None,
        client_identity: None,
        connect_address: None,
        thinclient_home: None,
    };
    atomic(&root.join("config.json"), &serde_json::to_vec_pretty(&config)?)?;
    Ok(())
}

pub fn validate_endpoint(endpoint: &str) -> Result<reqwest::Url> {
    let u = reqwest::Url::parse(endpoint)?;
    ensure!(
        u.scheme() == "https"
            && u.username().is_empty()
            && u.password().is_none()
            && u.query().is_none()
            && u.fragment().is_none(),
        "Aimee endpoint must be HTTPS without embedded credentials or query"
    );
    Ok(u)
}

pub fn validate_connect_address(url: &reqwest::Url, address: std::net::SocketAddr) -> Result<()> {
    let host = url.host_str().context("endpoint hostname required")?;
    ensure!(
        host.parse::<std::net::IpAddr>().is_err() && !host.starts_with('['),
        "connect address requires a DNS-name endpoint"
    );
    ensure!(
        url.port_or_known_default() == Some(address.port()),
        "connect address port must match the endpoint"
    );
    Ok(())
}

pub fn connect(root: &Path, endpoint: &str, token: &str) -> Result<()> {
    connect_with_tls(root, endpoint, token, None, None)
}

pub fn connect_with_tls(
    root: &Path,
    endpoint: &str,
    token: &str,
    ca: Option<&[u8]>,
    identity: Option<&[u8]>,
) -> Result<()> {
    connect_with_address(root, endpoint, token, ca, identity, None)
}

pub fn connect_with_thinclient(root: &Path, endpoint: &str, home: &Path) -> Result<()> {
    let endpoint = validate_endpoint(endpoint)?.to_string();
    let home = fs::canonicalize(home)?;
    ensure!(home.is_dir(), "Aimee thin-client home must be a directory");
    let _guard = lock(root)?;
    let memory_root = root.join("memory");
    private_dir(&memory_root)?;
    let config = Config {
        schema: 1,
        endpoint,
        token_file: root.join("thinclient-managed"),
        memory_root,
        ca_file: None,
        client_identity: None,
        connect_address: None,
        thinclient_home: Some(home),
    };
    atomic(&root.join("config.json"), &serde_json::to_vec_pretty(&config)?)?;
    Ok(())
}

pub fn connect_with_address(
    root: &Path,
    endpoint: &str,
    token: &str,
    ca: Option<&[u8]>,
    identity: Option<&[u8]>,
    connect_address: Option<std::net::SocketAddr>,
) -> Result<()> {
    let u = validate_endpoint(endpoint)?;
    if let Some(address) = connect_address {
        validate_connect_address(&u, address)?;
    }
    if let Some(pem) = ca {
        reqwest::Certificate::from_pem(pem)?;
    }
    if let Some(pem) = identity {
        reqwest::Identity::from_pem(pem)?;
    }
    ensure!(
        !token.trim().is_empty() && token.len() <= 16384 && !token.trim().contains(['\r', '\n']),
        "invalid credential"
    );
    let _guard = lock(root)?;
    let credentials = root.join("credentials");
    private_dir(&credentials)?;
    let mut secret = tempfile::Builder::new()
        .prefix("credential-")
        .tempfile_in(&credentials)?;
    secret
        .as_file()
        .set_permissions(fs::Permissions::from_mode(0o600))?;
    secret.write_all(token.trim().as_bytes())?;
    secret.as_file().sync_all()?;
    let (_, token_file) = secret.keep().map_err(|e| e.error)?;
    let memory_root = root.join("memory");
    private_dir(&memory_root)?;
    let save_tls = |prefix: &str, data: Option<&[u8]>| -> Result<Option<PathBuf>> {
        data.map(|bytes| {
            let mut f = tempfile::Builder::new()
                .prefix(prefix)
                .tempfile_in(&credentials)?;
            f.as_file()
                .set_permissions(fs::Permissions::from_mode(0o600))?;
            f.write_all(bytes)?;
            f.as_file().sync_all()?;
            Ok(f.keep().map_err(|e| e.error)?.1)
        })
        .transpose()
    };
    let config = Config {
        schema: 1,
        endpoint: u.to_string(),
        token_file,
        memory_root,
        ca_file: save_tls("ca-", ca)?,
        client_identity: save_tls("identity-", identity)?,
        connect_address,
        thinclient_home: None,
    };
    atomic(
        &root.join("config.json"),
        &serde_json::to_vec_pretty(&config)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connect_address_preserves_named_tls_endpoint_and_port() {
        let dir = tempfile::tempdir().unwrap();
        let addr: std::net::SocketAddr = "127.0.0.1:8743".parse().unwrap();
        connect_with_address(dir.path(), "https://aimee.example:8743", "tok", None, None, Some(addr))
            .unwrap();
        let wrong_port: std::net::SocketAddr = "127.0.0.1:9999".parse().unwrap();
        assert!(
            connect_with_address(
                dir.path(),
                "https://aimee.example:8743",
                "tok",
                None,
                None,
                Some(wrong_port)
            )
            .is_err()
        );
        assert!(
            connect_with_address(
                dir.path(),
                "https://127.0.0.1:8743",
                "tok",
                None,
                None,
                Some(addr)
            )
            .is_err()
        );
    }

    #[test]
    fn connect_keeps_secrets_private_and_rejects_url_credentials() {
        let dir = tempfile::tempdir().unwrap();
        assert!(connect(dir.path(), "http://aimee.example", "tok").is_err());
        assert!(connect(dir.path(), "https://user:pass@aimee.example", "tok").is_err());
        assert!(connect(dir.path(), "https://aimee.example?q=1", "tok").is_err());
        assert!(connect(dir.path(), "https://aimee.example", "bad\ntoken").is_err());
        connect(dir.path(), "https://aimee.example:8743", "secret-token").unwrap();
        let cfg: Config =
            serde_json::from_slice(&fs::read(dir.path().join("config.json")).unwrap()).unwrap();
        assert_eq!(
            fs::metadata(&cfg.token_file).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(fs::read_to_string(&cfg.token_file).unwrap(), "secret-token");
    }
}
