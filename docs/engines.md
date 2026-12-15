# Supported Inference Engines (`SGLang`, `MLX`, `Strata`, `Basalt`, `llama.cpp`, `Radiance`, `vLLM`)

All six supported `aimee-native` models (`gemma4-e2b`, `gemma4-e4b`, `gemma4-12b`, `gemma4-26b`, `qwen3-8-27b`, `qwen4-35b-a3b`) share one Rust `InferenceEngine` interface (`distribution/launcher/src/engine/`) and one Python `EngineClient` registry (`aimee_native_runtime.engines`).

## Engine Matrix

| Engine | Subcommand | Default Upstream | Prefix / State Mechanism | Target Hardware |
|---|---|---|---|---|
| **vLLM** | `serve` | Built-in worker | Custom attention + hybrid GDN native banks | Single GPU CUDA / ROCm |
| **Radiance** | `serve-radiance` | `http://127.0.0.1:8000` | Named native banks (`/v1/native/banks`, `native_bank_id`) | ROCm / multi-GPU (`tp=2`) |
| **`llama.cpp`** | `serve-llamacpp` | `http://127.0.0.1:8080` | Slot state snapshots (`/slots/{id}?action=save\|restore`) | CUDA, ROCm, Vulkan, Metal, CPU |
| **SGLang** | `serve-sglang` | `http://127.0.0.1:30000` | RadixAttention automatic KV + hybrid prefix tree | Multi-GPU CUDA / ROCm |
| **MLX** | `serve-mlx` | `http://127.0.0.1:8080` | `mlx_lm.server` unified-memory prompt cache | Apple Silicon (macOS Metal) |
| **Strata** | `serve-strata` | `http://127.0.0.1:8080` | Memory + disk prefix cache for VRAM/RAM-split MoE | NVIDIA, AMD, Intel Arc, Apple Silicon |
| **Basalt** | `serve-basalt` | `http://127.0.0.1:8080` | Slot checkpoint / conversation cache (Blackwell NVFP4) | NVIDIA Blackwell (RTX 50-series / CUDA 13) |

All seven engines enforce the same Aimee mTLS thin-client authority check (fail-closed `HTTP 503`), `--store user|kb|all`, `--limit-tokens 64..=8192`, `X-Aimee-Persona` / `X-Aimee-Role` headers, prioritized `instructions`, compacted tool-loop hint fallback, and `session_start` baseline recall.

## Quick Start for Prefix-Caching Engines

Each command works on both `aimee-native` and any dedicated model plugin (`aimee-gemma4-*`, `aimee-qwen*`):

### SGLang (RadixAttention)
```bash
# Start SGLang with RadixAttention enabled (default)
python -m sglang.launch_server --model-path /models/qwen4-35b-a3b --port 30000

# Bridge Aimee Native memory
aimee-qwen4-35b-a3b serve-sglang --listen 127.0.0.1:8001 --upstream-url http://127.0.0.1:30000 --store all
```

### MLX (`mlx_lm.server`, Apple Silicon)
```bash
# Start mlx_lm.server with multi-slot prompt cache
mlx_lm.server --model /models/gemma4-26b-mlx --port 8080 --prompt-cache-size 8

# Bridge Aimee Native memory
aimee-gemma4-26b serve-mlx --listen 127.0.0.1:8001 --upstream-url http://127.0.0.1:8080 --store all
```

### Strata (Cross-Vendor MoE VRAM/RAM Offload)
```bash
# Bridge Aimee Native memory in front of Strata (:8080)
aimee-qwen4-35b-a3b serve-strata --listen 127.0.0.1:8001 --upstream-url http://127.0.0.1:8080 --store all
```

### Basalt (NVIDIA Blackwell / RTX 50-series)
```bash
# Bridge Aimee Native memory in front of Basalt (:8080, with conversation-cache-disk-mib enabled)
aimee-qwen4-35b-a3b serve-basalt --listen 127.0.0.1:8001 --upstream-url http://127.0.0.1:8080 --store all
```

Pass `--no-warm-on-cold` to skip the initial 1-token cold prefix warm-up call and let the first user turn populate the engine's prefix cache lazily.

For engine-specific details on the other backends, see:
- [vLLM usage and operations](usage.md)
- [Radiance all-model guide](radiance.md)
- [`llama.cpp` slot-persistence guide](llamacpp.md)
