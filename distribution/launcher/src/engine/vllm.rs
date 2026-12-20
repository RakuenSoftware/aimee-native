//! vLLM [`InferenceEngine`] implementation for enrolled model plugins.
//!
//! Owns vLLM serving configuration validation, enrolled recipient binding,
//! catalog initialization, and supervised worker/broker lifecycle so model
//! plugin clients (`aimee-model-client`) contain zero vLLM-specific logic.

use super::{InferenceEngine, MemoryPolicy, VllmArgs};
use crate::{Config, atomic, primitive, runtime, thin_client};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::Command};

/// Bound dedicated model-plugin metadata verified against its native library.
#[derive(Clone, Debug)]
pub struct VllmPluginBinding {
    pub adapter: String,
    pub python_module: String,
    pub library: PathBuf,
    pub library_sha256: String,
}

/// vLLM backend implementing the shared [`InferenceEngine`] interface.
#[derive(Clone, Debug)]
pub struct VllmEngine {
    pub root: PathBuf,
    pub memory_root: PathBuf,
    pub binding: VllmPluginBinding,
    pub args: VllmArgs,
}

impl VllmEngine {
    fn resolve_policy(&self, serving: &Value) -> Result<MemoryPolicy> {
        let store = self
            .args
            .store
            .clone()
            .or_else(|| {
                serving
                    .get("memory_store")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "all".to_string());
        let limit_tokens = match self.args.limit_tokens {
            Some(t) => t,
            None => match serving.get("max_memory_tokens").and_then(Value::as_u64) {
                Some(t) => t.try_into().context("max_memory_tokens out of range")?,
                None => 1024,
            },
        };
        MemoryPolicy::new(store, limit_tokens)
    }
}

impl InferenceEngine for VllmEngine {
    fn name(&self) -> &'static str {
        "vllm"
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            std::env::var("VLLM_API_KEY").is_ok_and(|key| !key.trim().is_empty()),
            "enrolled model serving requires VLLM_API_KEY"
        );
        ensure!(
            self.args.config.is_file(),
            "serving configuration not found: {}",
            self.args.config.display()
        );
        if let Some(store) = self.args.store.as_deref() {
            primitive::validate_store(store)?;
        }
        if let Some(limit) = self.args.limit_tokens {
            let _ = MemoryPolicy::new("all", limit)?;
        }
        Ok(())
    }

    fn serve(&self, connection: Config) -> Result<()> {
        let _lock = runtime::lock(&self.root)?;
        ensure!(
            fs::canonicalize(&connection.memory_root)? == fs::canonicalize(&self.memory_root)?,
            "connection belongs to another managed memory root"
        );
        thin_client::open(&connection)?;
        runtime::clean_sockets(&self.memory_root)?;

        let mut serving: Value = serde_json::from_slice(&fs::read(&self.args.config)?)?;
        ensure!(serving.is_object(), "invalid serving configuration");
        ensure!(
            serving.get("adapter").is_none() || serving["adapter"] == self.binding.adapter,
            "different model adapter selected"
        );
        let policy = self.resolve_policy(&serving)?;
        serving["memory_store"] = json!(policy.store);
        serving["max_memory_tokens"] = json!(policy.limit_tokens);

        let model_dir = PathBuf::from(serving["model"].as_str().context("model required")?);
        let config_path = if model_dir.join("config.json").is_file() {
            model_dir.join("config.json")
        } else {
            model_dir.join("params.json")
        };
        let config_raw = fs::read(config_path)?;
        let identity = thin_client::open(&connection)?;
        // Recipient is bound to the actual enrolled identity, never supplied
        // by the HTTP caller or an operator-maintained account map.
        let home = connection
            .thinclient_home
            .as_ref()
            .context("thin client required")?;
        let recipient = hex::encode(Sha256::digest(
            [
                connection.endpoint.as_bytes(),
                &fs::read(home.join("tls/client.crt"))?,
            ]
            .concat(),
        ));
        let actual = hex::encode(Sha256::digest(config_raw));
        primitive::fetch(&identity.http, &connection, "native memory connection", 64)?;

        serving["adapter"] = json!(self.binding.adapter);
        serving["python_module"] = json!(self.binding.python_module);
        serving["library"] = json!(self.binding.library);
        serving["library_sha256"] = json!(self.binding.library_sha256);
        serving["native_runtime_version"] = json!(env!("CARGO_PKG_VERSION"));
        serving["recipient"] = json!(recipient);
        serving["model_config_sha256"] = json!(actual);
        serving["catalog"] = json!(self.memory_root.join("catalog.json"));
        serving["control_socket"] = json!(self.memory_root.join("control.sock"));
        serving["selection_socket"] = json!(self.memory_root.join("selection.sock"));
        serving["preparation_root"] = json!(self.memory_root.join("prepared-model"));
        serving["native_preparation_enabled"] = json!(true);
        serving["start_paused"] = json!(true);
        if serving.get("host_memory_budget").is_none() {
            serving["host_memory_budget"] = json!(8u64 * 1024 * 1024 * 1024);
        }
        if serving.get("device_memory_budget").is_none() {
            serving["device_memory_budget"] = json!(512u64 * 1024 * 1024);
        }
        if serving.get("native_system_context").is_none() {
            serving["native_system_context"] = json!("");
        }
        ensure!(
            serving["serve"].get("host").is_none() || serving["serve"]["host"] == "127.0.0.1",
            "enrolled plugin serves one owner on loopback"
        );
        if !serving["serve"].is_object() {
            serving["serve"] = json!({});
        }
        serving["serve"]["host"] = json!("127.0.0.1");
        ensure!(
            serving["serve"].get("tensor_parallel_size").is_none()
                || serving["serve"]["tensor_parallel_size"] == 1,
            "enrolled preparation requires the certified single-GPU profile"
        );
        for mode in [
            "async_scheduling",
            "enable_prefix_caching",
            "enable_model_compilation",
            "enable_piecewise_graphs",
            "v2_model_runner",
        ] {
            ensure!(
                serving["serve"].get(mode).is_none() || serving["serve"][mode] == false,
                "enrolled preparation requires eager synchronous V1 serving"
            );
        }

        atomic(
            &self.memory_root.join("catalog.json"),
            &serde_json::to_vec(&json!({
                "recipient": recipient,
                "model_config_sha256": actual,
                "publications": {}
            }))?,
        )?;
        let serving_path = self.root.join("serving.json");
        atomic(&serving_path, &serde_json::to_vec(&serving)?)?;

        let python = std::env::var_os("AIMEE_VLLM_PYTHON")
            .context("launch through the installed model plugin command")?;
        let mut runtime_cmd = Command::new(python);
        runtime_cmd
            .args([
                "-c",
                &format!("from {}.cli import main; main()", self.binding.python_module),
                "--config",
            ])
            .arg(&serving_path);
        runtime::supervise(
            &self.root,
            &mut runtime_cmd,
            &self.binding.adapter,
            16 * 1024 * 1024 * 1024,
            self.memory_root.join("selection.sock"),
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vllm_engine_resolves_memory_policy_from_args_and_config() {
        let engine = VllmEngine {
            root: PathBuf::from("/tmp/root"),
            memory_root: PathBuf::from("/tmp/root/memory"),
            binding: VllmPluginBinding {
                adapter: "gemma4-12b".into(),
                python_module: "aimee_gemma4_12b".into(),
                library: PathBuf::from("/tmp/libaimee_native.so"),
                library_sha256: "0".repeat(64),
            },
            args: VllmArgs {
                config: PathBuf::from("/tmp/serving.json"),
                store: None,
                limit_tokens: None,
            },
        };
        assert_eq!(engine.name(), "vllm");
        let default_policy = engine.resolve_policy(&json!({})).unwrap();
        assert_eq!(default_policy, MemoryPolicy::new("all", 1024).unwrap());
        let cfg_policy = engine
            .resolve_policy(&json!({"memory_store": "kb", "max_memory_tokens": 2048}))
            .unwrap();
        assert_eq!(cfg_policy, MemoryPolicy::new("kb", 2048).unwrap());
        assert!(engine.resolve_policy(&json!({"memory_store": "bad"})).is_err());
    }
}
