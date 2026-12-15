# Aimee Native

Aimee Native delivers Aimee-authorized memory to local models as model-native
state instead of prompt text. Memory never enters `messages`. Aimee owns
authentication, source selection, authorization, and updates; this repository
owns the model adapters, native-bank preparation, and serving integration on
the inference host.

Putting memory in the chat prompt forces the model to re-read it on every turn
and mixes trusted memory state with untrusted conversation text. Native banks
separate the two. The inference host prepares the authorized working set into
attention KV and recurrent state, rechecks Aimee authority on every turn, and
refuses service if Aimee denies the request or goes unreachable. You operate
the model host and supply your own weights in exchange for keeping memory out
of the prompt and off third-party inference APIs.

## Supported engines and models

Six supported models share one Rust `InferenceEngine` interface and one Python
`EngineClient` registry across seven inference engines:

| Engine | Subcommand | Native state mechanism | Install path |
|---|---|---|---|
| **Radiance** | `serve-radiance` | Named native banks (`/v1/native/banks`, `native_bank_id`) | Build Rust launcher from source (or model plugin) |
| **vLLM** | `serve` | Dedicated attention and hybrid GDN native banks | Signed `v0.3.4` wheel bundle (or build from source) |
| **`llama.cpp`** | `serve-llamacpp` | Slot state snapshots (`/slots/{id}?action=save\|restore`) | Build Rust launcher from source (or model plugin) |
| **SGLang** | `serve-sglang` | RadixAttention KV and hybrid prefix tree | Build Rust launcher from source (or model plugin) |
| **MLX** | `serve-mlx` | `mlx_lm.server` unified-memory prompt cache (Apple Silicon) | Build Rust launcher from source (or model plugin) |
| **Strata** | `serve-strata` | Memory and disk prefix cache for VRAM/RAM-split MoE | Build Rust launcher from source (or model plugin) |
| **Basalt** | `serve-basalt` | Slot checkpoint and conversation cache (NVIDIA Blackwell) | Build Rust launcher from source (or model plugin) |

| Model | Package and console command | Backends |
|---|---|---|
| Gemma4 E2B | `aimee-gemma4-e2b` | All 7 engines |
| Gemma4 E4B | `aimee-gemma4-e4b` | All 7 engines |
| Gemma4 12B | `aimee-gemma4-12b` | All 7 engines |
| Gemma4 26B A4B | `aimee-gemma4-26b` | All 7 engines |
| Qwen 3.8 27B | `aimee-qwen3-8-27b` | All 7 engines |
| Qwen4 35B A3B | `aimee-qwen4-35b-a3b` | All 7 engines (source build; not in `v0.3.4` wheels) |

Start with [Installation](docs/install.md) for step-by-step setup on any
engine. Every engine requires an enrolled
[Aimee v1.0.2](https://github.com/RakuenSoftware/aimee/releases/tag/v1.0.2)
thin-client profile and locally supplied model weights. None requires a Go
checkout or a second model on the Aimee server.

## Authority boundary

| This repository | Aimee |
|---|---|
| Multi-engine native-memory launcher and model plugins | Authentication, enrollment, and revocation |
| Local native-bank preparation and warm caches | Authoritative memory storage, revisions, and lifecycle |
| Engine bridges (`serve`, `serve-radiance`, `serve-llamacpp`, `serve-sglang`, `serve-mlx`, `serve-strata`, `serve-basalt`) | Source selection (`POST /v1/native/primitive`) |
| Historical research tools, benchmarks, and evidence | Application deployment and memory backend selection |

Every turn rechecks source authority against Aimee over mTLS using the enrolled
thin-client profile (`remote.conf`, `tls/client.crt`, `tls/client.key`, and
`remote-ca.pem` when pinned). The runtime stores the profile path, not a copied
token or private key.

These guarantees have clear edges:

- **Fail closed on outage or denial.** If Aimee is unreachable or refuses
  access, the bridge returns HTTP **503** rather than serving a stale bank.
- **Delivered data is visible to the model host.** Once Aimee releases a record
  to the inference host, local code cannot hide it from a compromised host, and
  revocation does not retract bytes already delivered.
- **Qualification is per profile.** Passing CPU or protocol tests does not
  qualify a GPU stack. Signed `v0.3.4` wheels are qualified on a single NVIDIA
  RTX 5080 (CUDA 13.0, vLLM 0.30.0); Radiance 2.9.0 with Qwen4-35B-A3B has
  bare-metal validation on dual RX 7900 XTX (`tp=2`). Other engine/model
  combinations define the integration contract and need hardware qualification
  before production deployment.

## Documentation

| Task | Guide |
|---|---|
| Install the multi-engine launcher or signed v0.3.4 vLLM wheels | [Installation](docs/install.md) |
| Compare all 7 engines and start SGLang, MLX, Strata, or Basalt | [Supported engines](docs/engines.md) |
| Configure, run, and operate vLLM plugins | [vLLM plugin usage](docs/usage.md) |
| Run all 6 models on Radiance | [Radiance guide](docs/radiance.md) |
| Convert Qwen4-35B-A3B for Radiance and review `.252` benchmarks | [Radiance and Qwen4](docs/radiance-qwen4.md) |
| Run all 6 models on `llama.cpp` (`llama-server`) | [`llama.cpp` guide](docs/llamacpp.md) |
| Inspect the Aimee v1.0.2 `/v1/native/primitive` contract | [Aimee compatibility](docs/aimee-compatibility.md) |
| Build from source, run test suites, and package wheels | [Development](docs/development.md) |
| Review the signed v0.3.4 release and rollback procedure | [Release 0.3.4](docs/releases/0.3.4.md) |
| Browse all maintained guides and research archives | [Documentation map](docs/README.md) |
| Report a security issue or contribute | [Security](SECURITY.md), [Contributing](CONTRIBUTING.md) |

## License and preserved evidence

Current source is licensed under the **GNU AGPL v3.0** (`AGPL-3.0-only`); see
[LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and
[DATASETS.md](DATASETS.md). Model weights and external inference engines keep
their own licenses and are installed separately. New binary releases ship with
their exact corresponding source, license, and dependency notices.

Archived validation reports, benchmarks, signed release payloads, source
snapshots, and historical paths remain unchanged as evidence. Corrections go in
new reports rather than rewriting past records.
