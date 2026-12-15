//! Read the installed Aimee thin client's enrollment at request time.
//! The plugin stores only the profile path, never a second bearer or key.
use crate::Config;
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use std::{fs::{self, OpenOptions}, io::Read, os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt}, path::{Path, PathBuf}, time::Duration};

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

fn secret(path: &Path) -> Result<Vec<u8>> {
    let file = OpenOptions::new().read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path).with_context(|| format!("missing Aimee thin-client credential: {}", path.display()))?;
    let meta = file.metadata()?;
    ensure!(meta.is_file() && meta.uid() == unsafe { libc::geteuid() }
        && meta.permissions().mode() & 0o077 == 0,
        "Aimee thin-client credential must be an owner-only regular file");
    let mut bytes = Vec::new();
    file.take(65537).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 65536, "Aimee thin-client credential exceeds limit");
    Ok(bytes)
}

pub fn open(connection: &Config) -> Result<Authorization> {
    let home = connection.thinclient_home.as_ref().context("not a thin-client connection")?;
    let remote = String::from_utf8(secret(&home.join("remote.conf"))?)?;
    let mut lines = remote.lines();
    let endpoint = lines.next().context("Aimee thin-client endpoint missing")?;
    let token = lines.next().context("Aimee thin-client bearer missing")?.to_owned();
    ensure!(lines.next().is_none() && !token.is_empty() && token.len() <= 16384,
        "invalid Aimee thin-client remote configuration");
    ensure!(crate::validate_endpoint(endpoint)? == crate::validate_endpoint(&connection.endpoint)?,
        "Aimee thin-client endpoint changed; reconnect the plugin");
    let mut identity = secret(&home.join("tls/client.crt"))?;
    use sha2::{Digest, Sha256};
    let recipient = hex::encode(Sha256::digest([connection.endpoint.as_bytes(), identity.as_slice()].concat()));
    identity.push(b'\n');
    identity.extend(secret(&home.join("tls/client.key"))?);
    let mut builder = Client::builder().https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(3600))
        .identity(reqwest::Identity::from_pem(&identity)?);
    match fs::read(home.join("remote-ca.pem")) {
        Ok(_) => {
            let pin = secret(&home.join("remote-ca.pem"))?;
            builder = builder.use_preconfigured_tls(crate::thin_client_pinning::config(&pin, &identity)?);
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {},
        Err(error) => return Err(error.into()),
    }
    Ok(Authorization {http: builder.build()?, token, recipient})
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
}
