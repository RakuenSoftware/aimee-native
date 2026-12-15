# Documentation map

## Product guides

| Task | Guide |
|---|---|
| Install the multi-engine launcher or the v0.3.4 vLLM plugins | [Installation](install.md) |
| Compare all 7 engines and configure SGLang, MLX, Strata, or Basalt | [Supported engines](engines.md) |
| Configure, serve, upgrade, and troubleshoot vLLM plugins | [vLLM plugin usage](usage.md) |
| Run all 6 models on Radiance (`serve-radiance`) | [Radiance guide](radiance.md) |
| Convert Qwen4-35B-A3B for Radiance and inspect `.252` benchmarks | [Radiance and Qwen4](radiance-qwen4.md) |
| Run all 6 models on `llama.cpp` (`serve-llamacpp`) | [`llama.cpp` guide](llamacpp.md) |
| Check the Aimee v1.0.2 `/v1/native/primitive` contract | [Aimee compatibility](aimee-compatibility.md) |
| Build from source, run CPU/GPU suites, and build wheels | [Development](development.md) |
| Report a vulnerability | [Security](../SECURITY.md) |
| Contribute code or reports | [Contributing](../CONTRIBUTING.md) |

All seven engines talk to Aimee v1.0.2 over `POST /v1/native/primitive` with an
enrolled thin-client profile. Choosing Native, Cognee, or Hillock inside Aimee
changes Aimee's retrieval backend; it does not change which local model or
inference engine you run here.

## Releases and qualification evidence

These records document exact shipped artifacts and test runs. They are preserved
as-is; newer work adds reports instead of editing older evidence.

| Record | Scope |
|---|---|
| [Release 0.3.4](releases/0.3.4.md) | Signed v0.3.4 five-model vLLM wheel set, verification, and rollback |
| [Signed v0.3.4 bundle INSTALL.md](../distribution/release/github/v0.3.4/INSTALL.md) | Immutable installation sheet hashed in the v0.3.4 manifest |
| [Final v0.3.4 qualification](validation/public-release-20261103.md) | Clean install, upgrade, rollback, and restore checks (204 checks) |
| [Aimee v1.0.2 validation](validation/aimee-v1.0.2-20261103.md) | Live application protocol checks on `.252` |
| [RTX 5080 validation](validation/aimee-5080-20261103.md) | CUDA 13.0 execution checks for the rebuilt five-model wheel set |
| [Public release preparation](public-release.md) | 2026-11-03 AGPL transition, secret scan review, and release gates |
| [Model plugin layout](../distribution/vllm/MODEL_PLUGINS.md) | Dedicated plugin namespaces, ABI layout, and 0.3.2/0.3.3 history |

## Research and retired paths

The standalone Rust Qwen server, Python Qwen adapter, and Go sparse-image
publication tools are retained for research reproduction. They are separate from
enrolled multi-engine and vLLM plugin serving.

- **Measured results and design history:** [Research index](research-index.md)
- **Standalone Rust Qwen server:** [Rust runtime](rust-runtime.md)
- **Python reference adapter:** [qwen_aimee README](../integrations/qwen_aimee/README.md)
- **Sparse-image tools:** [Sparse memory README](../memory/sparse/README.md)
- **Distribution internals:** [Distribution README](../distribution/README.md) and
  [vLLM bridge README](../distribution/vllm/README.md)
