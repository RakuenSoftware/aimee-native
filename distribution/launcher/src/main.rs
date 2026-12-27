use aimee_native_launcher as native;
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Parser)]
#[command(version, about = "Aimee Native enrollment and multi-engine launcher")]
struct Cli {
    #[arg(long)]
    root: Option<PathBuf>,
    /// Direct path to a co-located aimee-embedded Unix socket (zero-HTTPS local UDS).
    /// Also honored via AIMEE_EMBEDDED_SOCKET when config.json is absent.
    #[arg(long)]
    embedded_socket: Option<PathBuf>,
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Save the Aimee endpoint. Read a scoped access token from standard input.
    Connect {
        endpoint: String,
        #[arg(long)]
        ca_file: Option<PathBuf>,
        /// PEM containing the enrolled client certificate and private key.
        #[arg(long)]
        client_identity: Option<PathBuf>,
        /// Dial this address while verifying the HTTPS endpoint hostname.
        #[arg(long)]
        connect_address: Option<std::net::SocketAddr>,
    },
    /// Connect using an existing, certificate-enrolled Aimee thin client (or
    /// directly over a co-located embedded Unix domain socket when present).
    ConnectAimee {
        /// Aimee's client home; defaults to AIMEE_HOME, AIMEE_PROFILE, or ~/.config/aimee.
        #[arg(long)]
        aimee_home: Option<PathBuf>,
    },
    /// Connect directly to a co-located aimee-embedded instance over its local
    /// Unix domain socket (zero HTTPS/TLS/mTLS on the same host).
    ConnectEmbedded {
        /// Path to aimee-http.sock; defaults to AIMEE_EMBEDDED_SOCKET,
        /// $AIMEE_HOME/aimee-http.sock, or /var/lib/aimee/aimee-http.sock.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Check the enrolled Aimee source primitive on this inference host.
    FetchPrimitive {
        query: String,
        #[arg(long, default_value_t = 1024)]
        limit_tokens: u32,
    },
    #[command(flatten)]
    ProxyEngine(native::engine::ProxyEngineCommand),
    /// Show installation/hardware information without reading credentials.
    Doctor,
}

fn enrolled_connection(root: &Path, home: &Path) -> Result<native::Config> {
    native::thin_client::enrolled_connection(
        root.join("thinclient-managed"),
        root.join("memory"),
        home,
    )
}

fn connect_from_aimee(root: &Path, home: &Path) -> Result<()> {
    let connection = enrolled_connection(root, home)?;
    if let Some(sock) = native::unix_socket_path(&connection.endpoint) {
        let http = reqwest::blocking::Client::new();
        native::primitive::fetch(&http, &connection, "native memory connection", 64)?;
        native::connect_embedded(root, sock)?;
        println!(
            "Connected directly to embedded Aimee over local Unix socket ({}).",
            sock.display()
        );
        return Ok(());
    }
    let current = native::thin_client::open(&connection)?;
    native::primitive::fetch_with_token(
        &current.http,
        &connection.endpoint,
        &current.token,
        "native memory connection",
        64,
    )?;
    native::connect_with_thinclient(root, &connection.endpoint, home)?;
    println!("Authenticated Aimee native-memory connection established.");
    Ok(())
}

fn embedded_socket_config(root: &Path, socket: &Path) -> Result<native::Config> {
    let endpoint = format!("unix:{}", socket.display());
    native::validate_unix_endpoint(&endpoint)?;
    Ok(native::Config {
        schema: 1,
        endpoint,
        token_file: root.join("embedded-uds-managed"),
        memory_root: root.join("memory"),
        ca_file: None,
        client_identity: None,
        connect_address: None,
        thinclient_home: None,
    })
}

fn load_runtime_connection(
    root: &Path,
    explicit_embedded_socket: Option<PathBuf>,
    missing_ctx: &str,
) -> Result<native::Config> {
    if let Some(sock) = explicit_embedded_socket {
        return embedded_socket_config(root, &sock);
    }
    let cfg_path = root.join("config.json");
    if cfg_path.exists() {
        return Ok(serde_json::from_slice(
            &fs::read(&cfg_path).with_context(|| missing_ctx.to_string())?,
        )?);
    }
    if let Some(env_sock) = std::env::var_os("AIMEE_EMBEDDED_SOCKET")
        && !env_sock.is_empty()
    {
        return embedded_socket_config(root, Path::new(&env_sock));
    }
    if let Ok(candidate) = native::thin_client::resolve_embedded_socket(None)
        && let Ok(meta) = fs::metadata(&candidate)
    {
        use std::os::unix::fs::FileTypeExt;
        if meta.file_type().is_socket() {
            return embedded_socket_config(root, &candidate);
        }
    }
    anyhow::bail!("{missing_ctx}")
}

fn connect_from_embedded(root: &Path, socket: Option<PathBuf>) -> Result<()> {
    let sock = native::thin_client::resolve_embedded_socket(socket)?;
    let connection = embedded_socket_config(root, &sock)?;
    let http = reqwest::blocking::Client::new();
    native::primitive::fetch(&http, &connection, "native memory connection", 64)?;
    native::connect_embedded(root, &sock)?;
    println!(
        "Connected directly to embedded Aimee over local Unix socket ({}).",
        sock.display()
    );
    Ok(())
}

fn root(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(std::path::absolute(p)?);
    }
    if let Some(p) = std::env::var_os("XDG_DATA_HOME") {
        return Ok(PathBuf::from(p).join("aimee-native"));
    }
    Ok(
        PathBuf::from(std::env::var_os("HOME").context("HOME or --root is required")?)
            .join(".local/share/aimee-native"),
    )
}

fn tls_client(
    ca: Option<&[u8]>,
    identity: Option<&[u8]>,
    endpoint: Option<&str>,
    address: Option<std::net::SocketAddr>,
) -> Result<reqwest::blocking::Client> {
    let builder = reqwest::blocking::Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(3600));
    let builder = if let Some(pem) = ca {
        builder.add_root_certificate(reqwest::Certificate::from_pem(pem)?)
    } else {
        builder
    };
    let builder = if let Some(pem) = identity {
        builder.identity(reqwest::Identity::from_pem(pem)?)
    } else {
        builder
    };
    let builder = if let Some(address) = address {
        let url =
            native::validate_endpoint(endpoint.context("dial override requires an endpoint")?)?;
        native::validate_connect_address(&url, address)?;
        builder.resolve(url.host_str().context("endpoint hostname required")?, address)
    } else {
        builder
    };
    Ok(builder.build()?)
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let root = root(cli.root)?;
    match cli.command {
        Action::Connect {
            endpoint,
            ca_file,
            client_identity,
            connect_address,
        } => {
            let mut token = String::new();
            io::stdin().read_to_string(&mut token)?;
            let ca = ca_file.as_ref().map(fs::read).transpose()?;
            let identity = client_identity.as_ref().map(fs::read).transpose()?;
            let http = tls_client(
                ca.as_deref(),
                identity.as_deref(),
                Some(&endpoint),
                connect_address,
            )?;
            native::primitive::fetch_with_token(&http, &endpoint, &token, "native memory connection", 64)?;
            native::connect_with_address(
                &root,
                &endpoint,
                &token,
                ca.as_deref(),
                identity.as_deref(),
                connect_address,
            )?;
            println!("Connected Aimee native-memory endpoint.");
        }
        Action::ConnectAimee { aimee_home } => {
            let home = native::thin_client::resolve_aimee_home(aimee_home)?;
            connect_from_aimee(&root, &home)?;
        }
        Action::ConnectEmbedded { socket } => {
            connect_from_embedded(&root, socket)?;
        }
        Action::FetchPrimitive {
            query,
            limit_tokens,
        } => {
            let connection =
                load_runtime_connection(&root, cli.embedded_socket, "connect Aimee first")?;
            let http = if native::thin_client::is_unix_endpoint(&connection.endpoint) {
                reqwest::blocking::Client::new()
            } else {
                let ca = connection.ca_file.as_ref().map(fs::read).transpose()?;
                let identity = connection.client_identity.as_ref().map(fs::read).transpose()?;
                tls_client(
                    ca.as_deref(),
                    identity.as_deref(),
                    Some(&connection.endpoint),
                    connection.connect_address,
                )?
            };
            let primitive = native::primitive::fetch(&http, &connection, &query, limit_tokens)?;
            println!("{}", serde_json::to_string_pretty(&primitive)?);
        }
        Action::ProxyEngine(cmd) => {
            let ctx = format!("connect Aimee before starting {}", cmd.subcommand_name());
            let connection = load_runtime_connection(&root, cli.embedded_socket, &ctx)?;
            return cmd.run(connection, None);
        }
        Action::Doctor => {
            let resolved = load_runtime_connection(&root, cli.embedded_socket, "unconnected").ok();
            let transport = match resolved.as_ref() {
                Some(cfg) if native::thin_client::is_unix_endpoint(&cfg.endpoint) => "unix",
                Some(_) => "https",
                None => "unconnected",
            };
            println!("root: {}", root.display());
            println!("connected: {}", resolved.is_some());
            println!("transport: {transport}");
            if let Some(cfg) = resolved.as_ref()
                && let Some(sock) = native::unix_socket_path(&cfg.endpoint)
            {
                println!("embedded_socket: {}", sock.display());
            }
            println!("supported_models: {}", native::engine::SUPPORTED_MODELS.join(", "));
            println!("engines: vllm, radiance, smoothinfer, llamacpp, sglang, mlx, strata, basalt");
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Aimee Native: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod aimee_enrollment_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::process::Command;

    #[test]
    fn incomplete_or_exposed_enrollment_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let remote = dir.path().join("remote.conf");
        fs::write(&remote, "https://memory.example:8743\ninvitation\n").unwrap();
        fs::set_permissions(&remote, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(
            native::thin_client::open(&enrolled_connection(dir.path(), dir.path()).unwrap())
                .is_err()
        );
        fs::set_permissions(&remote, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(native::thin_client::read_private_file(&remote).is_err());
    }

    #[test]
    fn reads_existing_aimee_client_identity() {
        let dir = tempfile::tempdir().unwrap();
        let tls = dir.path().join("tls");
        fs::create_dir(&tls).unwrap();
        let cert = tls.join("client.crt");
        let key = tls.join("client.key");
        let output = Command::new("openssl")
            .args([
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=thin-client",
                "-keyout",
                key.to_str().unwrap(),
                "-out",
                cert.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(output.status.success());
        fs::set_permissions(&key, fs::Permissions::from_mode(0o600)).unwrap();
        fs::set_permissions(&cert, fs::Permissions::from_mode(0o600)).unwrap();
        let remote = dir.path().join("remote.conf");
        fs::write(&remote, "https://memory.example:8743\ninvitation\n").unwrap();
        fs::set_permissions(&remote, fs::Permissions::from_mode(0o600)).unwrap();
        fs::copy(&cert, dir.path().join("remote-ca.pem")).unwrap();
        let connection = enrolled_connection(dir.path(), dir.path()).unwrap();
        let authorization = native::thin_client::open(&connection).unwrap();
        assert_eq!(connection.endpoint, "https://memory.example:8743");
        assert_eq!(authorization.token, "invitation");
        assert_eq!(authorization.recipient.len(), 64);
        fs::remove_file(dir.path().join("remote-ca.pem")).unwrap();
        assert!(native::thin_client::open(&connection).is_ok());
    }

    #[test]
    fn runtime_connection_auto_uses_embedded_socket_and_respects_explicit_config() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("aimee-http.sock");
        // Explicit embedded socket resolves directly without config.json
        let cfg = load_runtime_connection(dir.path(), Some(sock.clone()), "missing").unwrap();
        assert_eq!(cfg.endpoint, format!("unix:{}", sock.display()));
        assert!(native::thin_client::is_unix_endpoint(&cfg.endpoint));

        // Relative or traversal socket path is rejected
        assert!(
            load_runtime_connection(dir.path(), Some(PathBuf::from("../evil.sock")), "missing")
                .is_err()
        );

        // Explicit config.json takes precedence over ambient embedded defaults
        let remote_cfg = native::Config {
            schema: 1,
            endpoint: "https://remote.example:8743".into(),
            token_file: dir.path().join("token"),
            memory_root: dir.path().join("memory"),
            ca_file: None,
            client_identity: None,
            connect_address: None,
            thinclient_home: None,
        };
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec_pretty(&remote_cfg).unwrap(),
        )
        .unwrap();
        let loaded = load_runtime_connection(dir.path(), None, "missing").unwrap();
        assert_eq!(loaded.endpoint, "https://remote.example:8743");
    }
}
