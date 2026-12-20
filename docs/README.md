# Documentation map

```mermaid
flowchart TD
  Start["Choose your starting point"]
  Start -->|"Understand how 3-slot native banks work"| Arch["Architecture (docs/architecture.md)"]
  Start -->|"Install on a host"| Inst["Installation (docs/install.md)"]
  Start -->|"Enable in-runtime CLI tools"| Tools["Native CLI tools (docs/native-tools.md)"]
  Start -->|"Inspect wire protocol"| Compat["Aimee compatibility (docs/aimee-compatibility.md)"]
  Start -->|"Build or add an engine"| Dev["Development (docs/development.md)"]

  Inst -->|"Radiance (8 models)"| Rad["Radiance guide (docs/radiance.md)"]
  Inst -->|"llama.cpp (8 models)"| Llama["llama.cpp guide (docs/llamacpp.md)"]
  Inst -->|"SGLang, MLX, Strata, Basalt"| Eng["Supported engines (docs/engines.md)"]
  Inst -->|"Signed v0.3.4 vLLM plugins"| Usage["vLLM plugin usage (docs/usage.md)"]
  Rad -->|"Qwen4 IQ6R recipe and .252 benchmarks"| Q4["Radiance and Qwen4 (docs/radiance-qwen4.md)"]
```

## Product guides

| Task | Guide |
|---|---|
| Install the multi-engine launcher, signed `v0.3.4` vLLM plugins, or all 8 vLLM wheels from source | [Installation](install.md) |
| Understand the 3-slot layout, prefix caching, and failure modes | [Architecture](architecture.md) |
| Enable `--native-tools`, 5 model dialects, hybrid loop, and telemetry | [Native CLI tools](native-tools.md) |
| Compare all 7 engines, 8 models, and CLI flags | [Supported engines](engines.md) |
| Configure, serve, upgrade, and troubleshoot vLLM plugins | [vLLM plugin usage](usage.md) |
| Run all 8 models on Radiance (`serve-radiance`) | [Radiance guide](radiance.md) |
| Convert Qwen4-35B-A3B for Radiance and inspect `.252` benchmarks | [Radiance and Qwen4](radiance-qwen4.md) |
| Run all 8 models on `llama.cpp` (`serve-llamacpp`) | [`llama.cpp` guide](llamacpp.md) |
| Check Aimee v1.0.2 wire contracts (`/v1/native/primitive`, `/v1/native/tools`, `/v1/commands/*`, `/v1/memory/store`) | [Aimee compatibility](aimee-compatibility.md) |
| Build from source, run CPU/GPU suites, and build wheels | [Development](development.md) |
| Report a vulnerability | [Security](../SECURITY.md) |
| Contribute code or reports | [Contributing](../CONTRIBUTING.md) |

All seven engines talk to Aimee over mTLS using an enrolled thin-client
profile. Choosing Native, Cognee, or Hillock inside Aimee changes Aimee's
retrieval backend; it does not change which local model or inference engine you
run here.

## Releases and qualification evidence

These records document exact shipped artifacts and test runs. They are preserved
as-is; newer work adds reports instead of editing older evidence.

| Record | Scope |
|---|---|
| [Release 0.3.4](releases/0.3.4.md) | Signed `v0.3.4` five-model vLLM wheel set, verification, and rollback |
| [Signed v0.3.4 bundle INSTALL.md](../distribution/release/github/v0.3.4/INSTALL.md) | Immutable installation sheet hashed in the `v0.3.4` manifest |
| [Final v0.3.4 qualification](validation/public-release-20261103.md) | Clean install, upgrade, rollback, and restore checks (**204** checks) |
| [Aimee v1.0.2 validation](validation/aimee-v1.0.2-20261103.md) | Live application protocol checks on `.252` (**27** checks) |
| [RTX 5080 validation (2026-11-03)](validation/aimee-5080-20261103.md) | CUDA **13.0** execution checks for the rebuilt five-model wheel set |
| [Multi-engine RTX 5080 validation (2026-12-20)](validation/multi-engine-rtx5080-20261220.md) | All **8** models across **7** engines on RTX 5080 + **96 GiB** RAM (`llama.cpp`, SGLang, vLLM, Basalt, Strata, Radiance, MLX) |
| [Public release preparation](public-release.md) | 2026-11-03 AGPL transition, secret scan review, and release gates |
| [Model plugin layout](../distribution/vllm/MODEL_PLUGINS.md) | Dedicated plugin namespaces, ABI layout, and 0.3.2/0.3.3 history |

## Research and retired paths

The standalone Rust Qwen server, Python Qwen adapter, and Go sparse-image
publication tools remain for research reproduction. They are separate from
enrolled multi-engine and vLLM plugin serving.

- **Measured results and design history:** [Research index](research-index.md)
- **Standalone Rust Qwen server:** [Rust runtime](rust-runtime.md)
- **Python reference adapter:** [qwen_aimee README](../integrations/qwen_aimee/README.md)
- **Sparse-image tools:** [Sparse memory README](../memory/sparse/README.md)
- **Distribution internals:** [Distribution README](../distribution/README.md) and
  [vLLM bridge README](../distribution/vllm/README.md)
