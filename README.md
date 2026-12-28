# Aimee Native

Aimee Native delivers Aimee-authorized memory and CLI tools to local models
outside the chat prompt. Aimee owns authentication, source selection,
authorization, and updates; this repository owns the model adapters, local
native-bank preparation, hybrid tool loop, and serving bridges on the inference
host.

## Install

Start with [Installation](docs/install.md). Every path enrolls the inference
host against
[Aimee v1.0.2](https://github.com/RakuenSoftware/aimee/releases/tag/v1.0.2)
over mTLS first, then installs the runtime for your engine:

- **Smoothinfer, Radiance, `llama.cpp`, SGLang, MLX, Strata, or Basalt (all models):**
  [Path A: Multi-engine Rust launcher](docs/install.md#path-a-install-the-multi-engine-launcher-aimee-native).
- **Unmodified vLLM 0.30.0 (5 models, signed `v0.3.4` wheels):**
  [Path B: Signed vLLM model plugins](docs/install.md#path-b-install-the-signed-vllm-model-plugins-v034).
- **Unmodified vLLM 0.30.0 (all 8 models, including Qwen4, Muse Glimmer, and NemoChonk):**
  [Path C: Build all 8 vLLM plugins from source](docs/install.md#path-c-build-all-8-vllm-model-plugins-from-source).

No path requires a Go toolchain, an Aimee source checkout, or a second model on
the Aimee server. You supply local model weights and operate the model host.

## Why outside the prompt

Putting memory in the chat prompt forces the model to re-read it on every turn
and mixes trusted state with untrusted conversation text. Prepending dynamic
recall at token 0 also busts the engine's KV prefix cache whenever recalled
facts change. Aimee Native splits the prefix: static persona instructions
(**Slot 0**) and optional Native CLI tool definitions (**Slot 1**) stay warm at
the front of the bank, while turn-specific memory and prefetch context
(**Slot 2**) attach only to the current request tail.

```mermaid
flowchart LR
  Client["Client or Agent Harness"] -->|"OpenAI API (no memory in messages)"| Bridge["aimee-native Bridge or vLLM Plugin"]
  Bridge -->|"mTLS: /v1/native/primitive and /v1/native/tools"| Aimee["Aimee Server (:8743)"]
  Bridge -->|"In-runtime [R]/[W] CLI calls (optional)"| Aimee
  Bridge -->|"Slot 0+1 static bank + ephemeral Slot 2 tail"| Engine["Local Engine (Smoothinfer, Radiance, vLLM, llama.cpp, SGLang, MLX, Strata, Basalt)"]
  Bridge -.->|"Async --ingest-conversations: /v1/sessions/record_transcript + /v1/memory/store"| Aimee
  Engine -->|"Text or SSE stream"| Client
```

## Supported engines and models

**Seventeen** supported models run across **eight** inference engines through one
Rust `InferenceEngine` interface (`distribution/launcher/src/engine/`) and one
Python `EngineClient` registry (`aimee_native_runtime.engines`):

| Engine | Subcommand | Native state mechanism | Install path |
|---|---|---|---|
| **Smoothinfer** | `serve-smoothinfer` | True 3-slot native banks (`/v1/native/banks`, `native_bank_id`) across Attention KV and recurrent states | [Path A](docs/install.md#path-a-install-the-multi-engine-launcher-aimee-native) |
| **Radiance** | `serve-radiance` | Named static banks (`/v1/native/banks`, `native_bank_id`) + ephemeral Slot 2 tail | [Path A](docs/install.md#path-a-install-the-multi-engine-launcher-aimee-native) |
| **vLLM** | `serve` | Dedicated attention and hybrid GDN native banks | [Path B (`v0.3.4`)](docs/install.md#path-b-install-the-signed-vllm-model-plugins-v034) or [Path C (source)](docs/install.md#path-c-build-all-8-vllm-model-plugins-from-source) |
| **`llama.cpp`** | `serve-llamacpp` | Slot state snapshots (`/slots/{id}?action=save\|restore`) + ephemeral Slot 2 tail | [Path A](docs/install.md#path-a-install-the-multi-engine-launcher-aimee-native) |
| **SGLang** | `serve-sglang` | RadixAttention KV and hybrid prefix tree + ephemeral Slot 2 tail | [Path A](docs/install.md#path-a-install-the-multi-engine-launcher-aimee-native) |
| **MLX** | `serve-mlx` | `mlx_lm.server` unified-memory prompt cache (Apple Silicon) | [Path A](docs/install.md#path-a-install-the-multi-engine-launcher-aimee-native) |
| **Strata** | `serve-strata` | Memory and disk prefix cache for VRAM/RAM-split MoE | [Path A](docs/install.md#path-a-install-the-multi-engine-launcher-aimee-native) |
| **Basalt** | `serve-basalt` | Slot checkpoint and conversation cache (NVIDIA Blackwell) | [Path A](docs/install.md#path-a-install-the-multi-engine-launcher-aimee-native) |

| Model | Adapter ID | Tool dialect | Multi-engine launcher (6 HTTP engines) | Dedicated vLLM plugin |
|---|---|---|---|---|
| Gemma4 E2B | `gemma4-e2b` | `Gemma4` | Validated on `llama.cpp`, SGLang | `aimee-gemma4-e2b` (validated, `v0.3.4` wheels) |
| Gemma4 E4B | `gemma4-e4b` | `Gemma4` | Validated on `llama.cpp`, SGLang | `aimee-gemma4-e4b` (validated, `v0.3.4` wheels) |
| Gemma4 12B | `gemma4-12b` | `Gemma4` | Validated on `llama.cpp`, SGLang, Basalt | `aimee-gemma4-12b` (validated, `v0.3.4` wheels) |
| Gemma4 26B A4B | `gemma4-26b` | `Gemma4` | Validated on `llama.cpp`, SGLang, Basalt | `aimee-gemma4-26b` (validated, `v0.3.4` wheels) |
| Qwen 3.8 27B | `qwen3-8-27b` | `QwenXml` | Validated on `llama.cpp`, SGLang | `aimee-qwen3-8-27b` (validated, `v0.3.4` wheels) |
| Qwen4 35B A3B | `qwen4-35b-a3b` | `QwenXml` | Validated on Radiance **2.9.0+**, `llama.cpp`, SGLang, Basalt, Strata | `aimee-qwen4-35b-a3b` (source build) |
| Muse Glimmer 1.5 30B | `muse-glimmer-1.5-30b` | `MuseAtem` | Validated on Radiance **2.11.0+**, `llama.cpp` | `aimee-muse-glimmer-1-5-30b` (source build) |
| NemoChonk Nano 95B A7B | `nemochonk-nano-95b` | `MistralTekken` | Validated on Radiance **2.11.0+**, `llama.cpp`, Basalt, Strata | `aimee-nemochonk-nano-95b` (source build) |
| Inkling 2 Mini | `inkling-2-mini` | `Inkling2` | Supported via Radiance, `llama.cpp`, SGLang, Basalt, Strata | `aimee-inkling-2-mini` (source build) |
| DeepSeek-V3 / V3.1 / R1 | `deepseek-v3` | `DeepSeekDsml` | Supported via Smoothinfer, Radiance, `llama.cpp`, SGLang, Basalt, Strata | `aimee-deepseek-v3` (source build) |
| DeepSeek-V3.2 | `deepseek-v3.2` | `DeepSeekDsml` | Supported via Smoothinfer, Radiance, `llama.cpp`, SGLang, Basalt, Strata | `aimee-deepseek-v3-2` (source build) |
| DeepSeek-V4 Flash | `deepseek-v4-flash` | `DeepSeekDsml` | Supported via Smoothinfer, Radiance, `llama.cpp`, SGLang, Basalt, Strata | `aimee-deepseek-v4-flash` (source build) |
| DeepSeek-V4 Pro | `deepseek-v4-pro` | `DeepSeekDsml` | Supported via Smoothinfer, Radiance, `llama.cpp`, SGLang, Basalt, Strata | `aimee-deepseek-v4-pro` (source build) |
| MiniMax-M3.1-Flash | `minimax-m3.1-flash` | `MiniMaxXml` | Supported via Smoothinfer, Radiance, `llama.cpp`, SGLang, Basalt, Strata | `aimee-minimax-m3-1-flash` (source build) |
| MiniMax-M4 | `minimax-m4` | `MiniMaxXml` | Supported via Smoothinfer, Radiance, `llama.cpp`, SGLang, Basalt, Strata | `aimee-minimax-m4` (source build) |
| GLM-5.3-Flash | `glm-5.3-flash` | `GlmXml` | Supported via Smoothinfer, Radiance, `llama.cpp`, SGLang, Basalt, Strata | `aimee-glm-5-3-flash` (source build) |
| GLM-5.4 | `glm-5.4` | `GlmXml` | Supported via Smoothinfer, Radiance, `llama.cpp`, SGLang, Basalt, Strata | `aimee-glm-5-4` (source build) |

## Authority boundary

| This repository | Aimee |
|---|---|
| Multi-engine launcher, model plugins, and 9 model tool dialects | Authentication, enrollment, and revocation |
| Local native-bank preparation, static Slot 0+1 caches, and ephemeral Slot 2 tail | Authoritative memory storage, revisions, and lifecycle |
| In-runtime `[R]`/`[W]` CLI tool loop and `GET /v1/native/telemetry` | Source selection (`POST /v1/native/primitive`) and tool catalog (`POST /v1/native/tools`) |
| Async `:8001` conversation capture (`--ingest-conversations`) | Command execution (`POST /v1/commands/*`), transcripts (`POST /v1/sessions/record_transcript`), and writes (`POST /v1/memory/store`) |

Every turn checks Aimee over mTLS using the enrolled thin-client profile
(`remote.conf`, `tls/client.crt`, `tls/client.key`, and `remote-ca.pem` when
pinned). The runtime stores the profile path, not a copied token or private
key.

These guarantees have clear edges:

- **Authority outage behavior differs by runtime path.** Dedicated vLLM plugins
  (`serve`) fail closed with HTTP **503** if Aimee is unreachable, denies
  access, or enrollment changes. Multi-engine HTTP bridges (`serve-smoothinfer`,
  `serve-radiance`, `serve-llamacpp`, `serve-sglang`, `serve-mlx`, `serve-strata`,
  `serve-basalt`) degrade without Slot 2 memory recall instead of blocking
  local inference: they reuse a cached static Slot 0+1 bank if warm to protect
  the KV prefix cache, or forward without memory attached, and never inject
  unverified Slot 2 records. See [Architecture](docs/architecture.md#authority-failure-behavior-by-deployment-path).
- **Delivered data is visible to the model host.** Once Aimee releases a record
  to the inference host, local code cannot hide it from a compromised host, and
  revocation does not retract bytes already delivered.
- **Qualification is per profile.** Passing CPU or protocol tests does not
  qualify a GPU stack. Signed `v0.3.4` vLLM wheels are qualified on a single
  NVIDIA RTX 5080 (CUDA **13.0**, vLLM **0.30.0**). Bare-metal dual-RX 7900
  XTX (`tp=2`) validation on Radiance covers Qwen4-35B-A3B (**2.9.0+**), Muse
  Glimmer 1.5 30B (**2.11.0+**), and NemoChonk Nano 95B A7B (**2.11.0+**).
  Live multi-engine RTX 5080 validation (**8/8** `llama.cpp`, **6/8** SGLang,
  **5/8** vLLM + **8/8** GPU wheel gates, **4/4** Basalt, **2/2** Strata) is
  recorded in the
  [multi-engine RTX 5080 validation report](docs/validation/multi-engine-rtx5080-20261220.md).
  Other engine and model combinations define the integration contract and need
  local hardware qualification before production deployment.

## Conversation ingestion (`--ingest-conversations`)

Pass `--ingest-conversations` (or set `AIMEE_NATIVE_INGEST_CONVERSATIONS=1`) on
any HTTP bridge subcommand (`serve-smoothinfer`, `serve-radiance`,
`serve-llamacpp`, `serve-sglang`, `serve-mlx`, `serve-strata`, `serve-basalt`)
to feed completed `:8001` conversations back into Aimee off the hot path.

- **Non-blocking capture:** Completed streaming SSE, hybrid CLI tool-loop, and
  non-streaming JSON turns enqueue into a bounded 64-slot channel (`try_send`).
  A full queue drops the ingest item and increments `dropped_queue_full` instead
  of stalling token generation.
- **Clean dual writes:** The bridge snapshots client messages before attaching
  native banks, strips `<think>...</think>` blocks from the reply, and posts to
  `POST /v1/sessions/record_transcript` and `POST /v1/memory/store`
  (`store="user"`, `tier="L0"`, `kind="episode"`, deterministic
  `idempotency_key`) over the enrolled mTLS connection.
- **Session correlation and opt-out:** Supply `X-Aimee-Session` or
  `X-SmoothLLM-Session` to pin the session ID. Without a header, the bridge
  hashes model, scope, system prompt, and first user turn into a stable
  `native8001_<16hex>` ID so stateless multi-turn clients update the same
  transcript. Send `X-Aimee-Ingest: off`, `X-SmoothLLM-Skip-Ingest: 1`, or
  `X-Aimee-Internal: 1` to skip ingestion for internal or synthesis turns.
- **Telemetry:** `GET /v1/native/telemetry` reports
  `ingest_conversations_enabled` and `conversation_ingest` counters
  (`turns_enqueued`, `transcripts_ok`, `transcripts_err`, `memories_ok`,
  `memories_err`, `skipped`, `dropped_queue_full`, `deduplicated`).

## Documentation

| Task | Guide |
|---|---|
| Install the multi-engine launcher, signed `v0.3.4` vLLM wheels, or all 8 vLLM wheels from source | [Installation](docs/install.md) |
| Understand the 3-slot layout, prefix caching, and trust boundaries | [Architecture](docs/architecture.md) |
| Enable `--native-tools`, 6 model dialects, hybrid read/write loop, and telemetry | [Native CLI tools](docs/native-tools.md) |
| Compare all 7 engines, 8 models, and CLI flags | [Supported engines](docs/engines.md) |
| Configure, run, and troubleshoot vLLM plugins | [vLLM plugin usage](docs/usage.md) |
| Run all 8 models on Radiance (`serve-radiance`) | [Radiance guide](docs/radiance.md) |
| Convert Qwen4-35B-A3B for Radiance and review `.252` benchmarks | [Radiance and Qwen4](docs/radiance-qwen4.md) |
| Run all 8 models on `llama.cpp` (`serve-llamacpp`) | [`llama.cpp` guide](docs/llamacpp.md) |
| Inspect Aimee v1.0.2 wire contracts (`/v1/native/primitive`, `/v1/native/tools`, commands) | [Aimee compatibility](docs/aimee-compatibility.md) |
| Build from source, run test suites, and package wheels | [Development](docs/development.md) |
| Review the signed `v0.3.4` release and rollback procedure | [Release 0.3.4](docs/releases/0.3.4.md) |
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
