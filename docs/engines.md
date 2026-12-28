# Supported inference engines and models

**Seventeen** supported models run across **eight** inference engines through one
Rust `InferenceEngine` trait (`distribution/launcher/src/engine/`) and one
Python `EngineClient` registry (`aimee_native_runtime.engines`).

If you have not enrolled the host or built `aimee-native` yet, start with
[Installation](install.md).

## Shared engine architecture

One HTTP bridge (`http_bridge.rs`) handles Aimee mTLS lookups, Slot 0+1 static
fallback caching, ephemeral Slot 2 tail attachment, volatile billing-header
stripping, short-utility request bypass, and the hybrid native CLI tool loop
for all six proxy-based engines. Four automatic prefix-caching engines share a
single declarative `PrefixCacheEngine`:

```mermaid
flowchart TB
  CLI["aimee-native CLI or dedicated model plugin (aimee-model-client)"]
  CLI --> Trait["InferenceEngine trait (engine/mod.rs)"]

  Trait --> Vllm["VllmEngine (serve) -> AimeeWorker + model_broker.rs"]
  Trait --> Bridge["Shared OpenAI HTTP Bridge (engine/http_bridge.rs)"]

  Bridge --> Rad["RadianceEngine (serve-radiance) -> /v1/native/banks"]
  Bridge --> Llama["LlamaCppEngine (serve-llamacpp) -> /slots/id save/restore"]
  Bridge --> PC["PrefixCacheEngine (engine/prefix_cache.rs)"]

  PC --> SG["SGLang (:30000)"]
  PC --> MLX["MLX (:8080)"]
  PC --> ST["Strata (:8080)"]
  PC --> BA["Basalt (:8080)"]
```

## Engine comparison matrix

| Engine | Subcommand | Default upstream | Prefix or state mechanism | Authority outage behavior | Target hardware |
|---|---|---|---|---|---|
| **vLLM** | `serve` | Built-in worker | Custom attention and hybrid GDN native banks | Fail closed (**HTTP 503**) | Single-GPU CUDA / ROCm |
| **Radiance** | `serve-radiance` | `http://127.0.0.1:8000` | Named static banks (`/v1/native/banks`, `native_bank_id`) + ephemeral Slot 2 tail | Degrades without Slot 2 recall (reuses cached Slot 0+1) | ROCm / multi-GPU (`tp=2`) |
| **`llama.cpp`** | `serve-llamacpp` | `http://127.0.0.1:8080` | Slot `.bin` snapshots (`/slots/{id}?action=save\|restore`) + ephemeral Slot 2 tail | Degrades without Slot 2 recall (reuses cached Slot 0+1) | CUDA, ROCm, Vulkan, Metal, CPU |
| **SGLang** | `serve-sglang` | `http://127.0.0.1:30000` | RadixAttention KV and hybrid prefix tree + ephemeral Slot 2 tail | Degrades without Slot 2 recall (reuses cached Slot 0+1) | Multi-GPU CUDA / ROCm |
| **MLX** | `serve-mlx` | `http://127.0.0.1:8080` | `mlx_lm.server` unified-memory prompt cache + ephemeral Slot 2 tail | Degrades without Slot 2 recall (reuses cached Slot 0+1) | Apple Silicon (macOS Metal) |
| **Strata** | `serve-strata` | `http://127.0.0.1:8080` | Memory and disk prefix cache for VRAM/RAM-split MoE + ephemeral Slot 2 tail | Degrades without Slot 2 recall (reuses cached Slot 0+1) | NVIDIA, AMD, Intel Arc, Apple Silicon |
| **Basalt** | `serve-basalt` | `http://127.0.0.1:8080` | Slot checkpoint and conversation cache (Blackwell NVFP4) + ephemeral Slot 2 tail | Degrades without Slot 2 recall (reuses cached Slot 0+1) | NVIDIA Blackwell (RTX 50-series / CUDA 13) |

## Model matrix across engines

| Model | Adapter ID (`SUPPORTED_MODELS`) | Architecture | Tool dialect | vLLM plugin | Recorded hardware validation |
|---|---|---|---|---|---|
| Gemma4 E2B | `gemma4-e2b` | Attention + shared KV layers | `Gemma4` | `aimee-gemma4-e2b` (`v0.3.4`) | RTX 5080: `llama.cpp` (`b13546`), vLLM (`0.30.0`), SGLang (`1.0.1`) |
| Gemma4 E4B | `gemma4-e4b` | Attention + shared KV layers | `Gemma4` | `aimee-gemma4-e4b` (`v0.3.4`) | RTX 5080: `llama.cpp` (`b13546`), vLLM (`0.30.0`), SGLang (`1.0.1`) |
| Gemma4 12B | `gemma4-12b` | Sliding + global Attention | `Gemma4` | `aimee-gemma4-12b` (`v0.3.4`) | RTX 5080: `llama.cpp` (`b13546`), vLLM (`0.30.0`), SGLang (`1.0.1`), Basalt (`v0.10.0`) |
| Gemma4 26B A4B | `gemma4-26b` | MoE sliding + global Attention | `Gemma4` | `aimee-gemma4-26b` (`v0.3.4`) | RTX 5080: `llama.cpp` (`b13546`), vLLM (`0.30.0`), SGLang (`1.0.1`), Basalt (`v0.10.0`) |
| Qwen 3.8 27B | `qwen3-8-27b` | Hybrid Attention + Gated DeltaNet | `QwenXml` | `aimee-qwen3-8-27b` (`v0.3.4`) | RTX 5080: `llama.cpp` (`b13546`), vLLM (`0.30.0`, `UD-Q2_K_XL`), SGLang (`1.0.1`, `QUASAR-NVFP4`); RX 7900 XTX (`Q4_K_M`) |
| Qwen4 35B A3B | `qwen4-35b-a3b` | Hybrid MoE Attention + GDN + PLE | `QwenXml` | `aimee-qwen4-35b-a3b` (source build) | Dual RX 7900 XTX: Radiance **2.9.0+**; RTX 5080: `llama.cpp` (`b13546`), SGLang (`1.0.1`), Basalt (`v0.10.0`), Strata CUDA 13 |
| Muse Glimmer 1.5 30B | `muse-glimmer-1.5-30b` | Sliding + full Attention (ATEM) | `MuseAtem` | `aimee-muse-glimmer-1-5-30b` (source build) | Dual RX 7900 XTX: Radiance **2.11.0+**; RTX 5080: `llama.cpp` (`b13546`) |
| NemoChonk Nano 95B A7B | `nemochonk-nano-95b` | Hybrid MoE + linear state (Tekken v15) | `MistralTekken` | `aimee-nemochonk-nano-95b` (source build) | Dual RX 7900 XTX: Radiance **2.11.0+**; RTX 5080: `llama.cpp` (`b13546`), Basalt (`v0.10.0`), Strata CUDA 13 |
| Inkling 2 Mini | `inkling-2-mini` | Looped MoE sliding + full Attention (24 physical / 48 logical layers) | `Inkling2` | `aimee-inkling-2-mini` (source build) | Contract & CPU ABI validated; awaiting local GPU qualification |
| DeepSeek-V3 / V3.1 / R1 | `deepseek-v3` | MLA MoE (61 layers, 576-dim compressed latent KV, YaRN) | `DeepSeekDsml` | `aimee-deepseek-v3` (source build) | Contract & CPU ABI validated; awaiting local GPU qualification |
| DeepSeek-V3.2 | `deepseek-v3.2` | MLA + DSA Lightning Indexer MoE (61 layers, top-2048 sparse) | `DeepSeekDsml` | `aimee-deepseek-v3-2` (source build) | Contract & CPU ABI validated; awaiting local GPU qualification |
| DeepSeek-V4 Flash | `deepseek-v4-flash` | MLA + DSA + HC MoE (43 layers, 256 experts, top-1024 sparse) | `DeepSeekDsml` | `aimee-deepseek-v4-flash` (source build) | Contract & CPU ABI validated; awaiting local GPU qualification |
| DeepSeek-V4 Pro | `deepseek-v4-pro` | MLA + DSA + HC MoE (61 layers, 384 experts, top-1024 sparse) | `DeepSeekDsml` | `aimee-deepseek-v4-pro` (source build) | Contract & CPU ABI validated; awaiting local GPU qualification |
| MiniMax-M3.1-Flash | `minimax-m3.1-flash` | Block-sparse GQA MoE (60 layers, 128 experts, partial RoPE 0.5) | `MiniMaxXml` | `aimee-minimax-m3-1-flash` (source build) | Contract & CPU ABI validated; awaiting local GPU qualification |
| MiniMax-M4 | `minimax-m4` | MSA2 block-sparse GQA MoE (68 layers, 384 experts, partial RoPE 0.25) | `MiniMaxXml` | `aimee-minimax-m4` (source build) | Contract & CPU ABI validated; awaiting local GPU qualification |
| GLM-5.3-Flash | `glm-5.3-flash` | Hybrid KDA linear + sparse NoPE MLA MoE (45 layers: 34 KDA + 11 MLA, 288 experts) | `GlmXml` | `aimee-glm-5-3-flash` (source build) | Contract & CPU ABI validated; awaiting local GPU qualification |
| GLM-5.4 | `glm-5.4` | Looped MLA + DSA MoE (78 physical / 106 logical layers, 256 experts) | `GlmXml` | `aimee-glm-5-4` (source build) | Contract & CPU ABI validated; awaiting local GPU qualification |

See the [multi-engine RTX 5080 validation report](validation/multi-engine-rtx5080-20261220.md)
for exact timings, offload flags, and upstream engine boundaries (such as
single-card dense VRAM limits on Basalt and upstream vLLM `0.30.0` / SGLang
`1.0.1` model-loader gaps). Unvalidated engine and model pairs define the
integration contract and require hardware qualification on your target stack
before production use.

## Shared behavior across all HTTP-bridged engines

Every proxy engine running on `http_bridge.rs` enforces the same core contract:

- **Three-slot static/ephemeral split:** Slot 0 (`instructions`) and Slot 1
  (Native CLI Tool Bank) warm once per model as an immutable prefix (up to
  **8** warm banks per model in LRU order). Dynamic Slot 2 (`records` plus
  resolved prefetch context) attaches ephemerally as `<aimee-memory>` on the
  current request tail only. See [Architecture](architecture.md).
- **Memory selection controls:** `--store user|kb|all` (default `all`),
  `--limit-tokens` in **64..=8192** (default **6,144**), compacted tool-loop
  hint fallback (`user` -> `assistant` -> `tool` -> `system` -> `prompt`), and
  `session_start` baseline recall when a lexical query returns zero records.
- **Context headers and inference:** Forwards `X-Aimee-Persona`,
  `X-Aimee-Role`, `X-Aimee-Project`, `X-Aimee-Workspace`, `X-Aimee-Cwd`,
  `X-Aimee-Native-Tools`, and `X-Aimee-Native-Budget`, and infers missing
  `project`/`cwd` from working-directory lines in messages.
- **Prefix-cache protections:** Strips volatile `x-anthropic-billing-header:`
  lines from `system`/`developer` messages, skips injection on short
  non-thinking utility requests (`reasoning_effort: "none"`, no `tools`,
  `max_tokens` in **1..=512**), and exposes `GET /v1/native/telemetry`,
  `GET /v1/models`, `GET /health`, and `GET /v1/health`.

## Quick start for prefix-caching engines

Each command below works on both the standalone `aimee-native` binary and any
dedicated model plugin (`aimee-gemma4-*`, `aimee-qwen*`). Pass
`--no-warm-on-cold` to skip the initial 1-token cold warm-up call and let the
first user turn populate the engine's prefix cache lazily.

### SGLang (RadixAttention)

```sh
python -m sglang.launch_server --model-path /models/qwen4-35b-a3b --port 30000

aimee-native --root /var/lib/aimee-native serve-sglang \
  --listen 127.0.0.1:8001 \
  --upstream-url http://127.0.0.1:30000 \
  --store all
```

On a single 16 GiB GPU with host RAM offload, pass `--cpu-offload-gb N` for
Gemma 4 and Qwen 3.8 (`--fp4-gemm-backend marlin` for NVFP4 checkpoints), or
`--enable-paged-experts --paged-experts-num-resident 32 --paged-experts-host-memory-gb 64`
for Qwen4-35B-A3B FP8 so pinned PLE host embeddings stay off the device.

### MLX (`mlx_lm.server`, Apple Silicon)

```sh
mlx_lm.server --model /models/gemma4-26b-mlx --port 8080 --prompt-cache-size 8

aimee-native --root "$HOME/.local/share/aimee-native" serve-mlx \
  --listen 127.0.0.1:8001 \
  --upstream-url http://127.0.0.1:8080 \
  --store all
```

### Strata (cross-vendor MoE VRAM/RAM offload)

```sh
aimee-native --root /var/lib/aimee-native serve-strata \
  --listen 127.0.0.1:8001 \
  --upstream-url http://127.0.0.1:8080 \
  --store all
```

### Basalt (NVIDIA Blackwell / RTX 50-series)

Start Basalt with `conversation-cache-disk-mib` enabled on `:8080`, then run:

```sh
aimee-native --root /var/lib/aimee-native serve-basalt \
  --listen 127.0.0.1:8001 \
  --upstream-url http://127.0.0.1:8080 \
  --store all
```

### Prefix-cache CLI flags (`serve-sglang`, `serve-mlx`, `serve-strata`, `serve-basalt`)

| Flag | Default | Purpose |
|---|---|---|
| `--listen` | `127.0.0.1:8001` | Local OpenAI-compatible HTTP ingress address |
| `--upstream-url` | `:30000` (SGLang), `:8080` (MLX, Strata, Basalt) | Upstream inference server base URL |
| `--model` | none | Fallback model ID when omitted from a chat request body |
| `--limit-tokens` | `6144` | Token budget requested from `/v1/native/primitive` (**64..=8192**) |
| `--store` | `all` | Memory store scope: `all`, `user`, or `kb` |
| `--no-warm-on-cold` | `false` | Skip the 1-token cold prefix warm-up call and warm lazily on turn 1 |

To enable Slot 1 Native CLI tools on a prefix-caching engine or `llama.cpp`,
send `X-Aimee-Native-Tools: true` (and optional `X-Aimee-Native-Budget`) per
request, or use `--native-tools` on `serve-radiance`. See
[Native CLI tools](native-tools.md).

## Engine-specific guides

- **vLLM (`serve`):** [vLLM plugin usage](usage.md)
- **Radiance (`serve-radiance`):** [Radiance guide](radiance.md) and
  [Qwen4-35B-A3B recipe and validation](radiance-qwen4.md)
- **`llama.cpp` (`serve-llamacpp`):** [`llama.cpp` guide](llamacpp.md)
