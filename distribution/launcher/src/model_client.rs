//! Shared connection and engine dispatcher for dedicated model plugins.
//!
//! Model semantics belong to the dedicated adapter supplied by the installed
//! plugin's binding contract. Engine-specific serving logic belongs to
//! `aimee_native_launcher::engine` (`VllmEngine`, `RadianceEngine`, etc.) so no
//! engine code is replicated in client binaries.
use aimee_native_launcher as native;
use aimee_native_launcher::engine::{
    self, LlamaCppArgs, PrefixCacheArgs, RadianceArgs, VllmArgs,
    llamacpp::LlamaCppEngine,
    prefix_cache::{BASALT_PROFILE, MLX_PROFILE, PrefixCacheEngine, SGLANG_PROFILE, STRATA_PROFILE},
    radiance::RadianceEngine,
    vllm::{VllmEngine, VllmPluginBinding},
};
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

#[derive(serde::Deserialize)]
struct PluginBinding {
    adapter: String,
    python_module: String,
    library_sha256: String,
}

#[derive(Parser)]
struct Cli {
    #[arg(long, global = true)]
    root: Option<PathBuf>,
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    ConnectAimee {
        #[arg(long)]
        aimee_home: Option<PathBuf>,
    },
    /// Serve the bound model with vLLM.
    Serve(VllmArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of a Radiance server.
    ServeRadiance(RadianceArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of a llama.cpp (`llama-server`) instance.
    ServeLlamacpp(LlamaCppArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of an SGLang server (RadixAttention).
    ServeSglang(PrefixCacheArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of an MLX (`mlx_lm.server`) instance.
    ServeMlx(PrefixCacheArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of a Strata server.
    ServeStrata(PrefixCacheArgs),
    /// Serve an OpenAI-compatible native-memory bridge in front of a Basalt server (Blackwell).
    ServeBasalt(PrefixCacheArgs),
    #[command(hide = true)]
    MemoryAgent {
        #[arg(long)]
        serving: PathBuf,
        #[arg(long)]
        model: String,
        #[arg(long)]
        disk_budget: u64,
    },
}

fn open_enrolled_connection(connection_path: &PathBuf, memory: &PathBuf) -> Result<native::Config> {
    let connection: native::Config = serde_json::from_slice(
        &fs::read(connection_path).context("connect Aimee before starting serve")?,
    )?;
    ensure!(
        fs::canonicalize(&connection.memory_root)? == fs::canonicalize(memory)?,
        "connection belongs to another managed memory root"
    );
    native::thin_client::open(&connection)?;
    Ok(connection)
}

fn main() -> Result<()> {
    let options = Cli::parse();
    let contract = PathBuf::from(
        std::env::var_os("AIMEE_NATIVE_PLUGIN_CONTRACT")
            .context("launch through an installed dedicated model plugin")?,
    );
    ensure!(contract.is_absolute(), "plugin contract must be absolute");
    let binding: PluginBinding = serde_json::from_slice(&fs::read(&contract)?)?;
    ensure!(
        native::component(&binding.adapter) && !binding.adapter.contains('.'),
        "invalid adapter binding"
    );
    ensure!(
        !binding.python_module.is_empty()
            && binding
                .python_module
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
        "invalid plugin module binding"
    );
    let library = contract
        .parent()
        .context("missing plugin directory")?
        .join("libaimee_native.so");
    ensure!(
        hex::encode(Sha256::digest(fs::read(&library)?)) == binding.library_sha256,
        "plugin library does not match binding contract"
    );

    let root = options.root.unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").expect("HOME required"))
            .join(".local/share/aimee")
            .join(&binding.adapter)
    });
    ensure!(root.is_absolute(), "plugin root must be absolute");
    native::private_dir(&root)?;
    let memory = root.join("memory");
    native::private_dir(&memory)?;
    let connection_path = root.join("connection.json");

    match options.command {
        Action::ConnectAimee { aimee_home } => {
            let home = native::thin_client::resolve_aimee_home(aimee_home)?;
            // The shared thin-client reader checks ownership, mode, certificate
            // and endpoint on every request; only this profile path is stored.
            let remote = fs::read_to_string(home.join("remote.conf"))?;
            let connection = native::Config {
                schema: 1,
                endpoint: remote
                    .lines()
                    .next()
                    .context("missing enrolled endpoint")?
                    .to_owned(),
                token_file: root.join("unused"),
                memory_root: memory,
                ca_file: None,
                client_identity: None,
                connect_address: None,
                thinclient_home: Some(home),
            };
            let auth = native::thin_client::open(&connection)?;
            native::primitive::fetch(&auth.http, &connection, "native memory connection", 64)?;
            native::atomic(&connection_path, &serde_json::to_vec(&connection)?)?;
            println!("Connected using the existing Aimee enrollment.");
        }
        Action::MemoryAgent {
            serving,
            model,
            disk_budget: _,
        } => {
            ensure!(
                model == binding.adapter,
                "selection broker belongs to a different model binding"
            );
            let connection = serde_json::from_slice(&fs::read(connection_path)?)?;
            native::model_broker::serve(connection, &serving)?;
        }
        Action::Serve(args) => {
            let connection: native::Config = serde_json::from_slice(
                &fs::read(&connection_path).context("connect Aimee before starting serve")?,
            )?;
            let vllm = VllmEngine {
                root,
                memory_root: memory,
                binding: VllmPluginBinding {
                    adapter: binding.adapter,
                    python_module: binding.python_module,
                    library,
                    library_sha256: binding.library_sha256,
                },
                args,
            };
            engine::run(&vllm, connection)?;
        }
        Action::ServeRadiance(args) => {
            let connection = open_enrolled_connection(&connection_path, &memory)?;
            let radiance = RadianceEngine::from_args(args, Some(binding.adapter));
            engine::run(&radiance, connection)?;
        }
        Action::ServeLlamacpp(args) => {
            let connection = open_enrolled_connection(&connection_path, &memory)?;
            let llamacpp = LlamaCppEngine::from_args(args, Some(binding.adapter));
            engine::run(&llamacpp, connection)?;
        }
        Action::ServeSglang(args) => {
            let connection = open_enrolled_connection(&connection_path, &memory)?;
            let eng = PrefixCacheEngine::from_args(SGLANG_PROFILE, args, Some(binding.adapter));
            engine::run(&eng, connection)?;
        }
        Action::ServeMlx(args) => {
            let connection = open_enrolled_connection(&connection_path, &memory)?;
            let eng = PrefixCacheEngine::from_args(MLX_PROFILE, args, Some(binding.adapter));
            engine::run(&eng, connection)?;
        }
        Action::ServeStrata(args) => {
            let connection = open_enrolled_connection(&connection_path, &memory)?;
            let eng = PrefixCacheEngine::from_args(STRATA_PROFILE, args, Some(binding.adapter));
            engine::run(&eng, connection)?;
        }
        Action::ServeBasalt(args) => {
            let connection = open_enrolled_connection(&connection_path, &memory)?;
            let eng = PrefixCacheEngine::from_args(BASALT_PROFILE, args, Some(binding.adapter));
            engine::run(&eng, connection)?;
        }
    }
    Ok(())
}
