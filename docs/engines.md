# Supported inference engines

All six supported models (`gemma4-e2b`, `gemma4-e4b`, `gemma4-12b`,
`gemma4-26b`, `qwen3-8-27b`, and `qwen4-35b-a3b`) share one Rust
`InferenceEngine` interface (`distribution/launcher/src/engine/`) and one
Python `EngineClient` registry (`aimee_native_runtime.engines`).

If you have not enrolled the host or built `aimee-native` yet, start with
[Installation](install.md).

## Engine matrix

| Engine | Subcommand | Default upstream | Prefix or state mechanism | Target hardware |
|---|---|---|---|---|
| **vLLM** | `serve` | Built-in worker | Custom attention and hybrid GDN native banks | Single-GPU CUDA / ROCm |
| **Radiance** | `serve-radiance` | `http://127.0.0.1:8000` | Named native banks (`/v1/native/banks`, `native_bank_id`) | ROCm / multi-GPU (`tp=2`) |
| **`llama.cpp`** | `serve-llamacpp` | `http://127.0.0.1:8080` | Slot state snapshots (`/slots/{id}?action=save\|restore`) | CUDA, ROCm, Vulkan, Metal, CPU |
| **SGLang** | `serve-sglang` | `http://127.0.0.1:30000` | RadixAttention KV and hybrid prefix tree | Multi-GPU CUDA / ROCm |
| **MLX** | `serve-mlx` | `http://127.0.0.1:8080` | `mlx_lm.server` unified-memory prompt cache | Apple Silicon (macOS Metal) |
| **Strata** | `serve-strata` | `http://127.0.0.1:8080` | Memory and disk prefix cache for VRAM/RAM-split MoE | NVIDIA, AMD, Intel Arc, Apple Silicon |
| **Basalt** | `serve-basalt` | `http://127.0.0.1:8080` | Slot checkpoint and conversation cache (Blackwell NVFP4) | NVIDIA Blackwell (RTX 50-series / CUDA 13) |

Every engine enforces the same Aimee authority rules: mTLS thin-client checks
on every turn (fail-closed HTTP **503**), `--store user|kb|all` (default
`all`), `--limit-tokens` in **64..=8192**, `X-Aimee-Persona` and
`X-Aimee-Role` header forwarding, front-loaded `instructions`, compacted
tool-loop hint fallback, and `session_start` baseline recall.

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

## Engine-specific guides

- **vLLM (`serve`):** [vLLM plugin usage](usage.md)
- **Radiance (`serve-radiance`):** [Radiance guide](radiance.md) and
  [Qwen4-35B-A3B recipe and validation](radiance-qwen4.md)
- **`llama.cpp` (`serve-llamacpp`):** [`llama.cpp` guide](llamacpp.md)
