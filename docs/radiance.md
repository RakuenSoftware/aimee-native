# Aimee Native Memory with Radiance (`serve-radiance`)

This guide covers running **all six supported Aimee Native models** on **Radiance** with Aimee Native Memory (`serve-radiance`), keeping personal and KB memory outside the chat prompt while sharing the same Aimee mTLS enrollment and authority semantics as the vLLM backend.

For the Qwen4-35B-A3B `IQ6R` conversion recipe and bare-metal `.252` throughput/protocol validation results, see [Qwen4 Native Memory with Radiance](radiance-qwen4.md).

## Supported Models

Every supported model works on both **vLLM** (`serve`) and **Radiance** (`serve-radiance`), either through its dedicated model plugin command or through the standalone `aimee-native` launcher:

| Model | Adapter ID / Package | Architecture | Native State on Radiance |
|---|---|---|---|
| Gemma4 E2B | `aimee-gemma4-e2b` (`gemma4-e2b`) | Attention + shared KV layers | Paged Attention KV (`prefix_cache`) |
| Gemma4 E4B | `aimee-gemma4-e4b` (`gemma4-e4b`) | Attention + shared KV layers | Paged Attention KV (`prefix_cache`) |
| Gemma4 12B | `aimee-gemma4-12b` (`gemma4-12b`) | Attention (sliding + global) | Paged Attention KV (`prefix_cache`) |
| Gemma4 26B A4B | `aimee-gemma4-26b` (`gemma4-26b`) | MoE Attention (sliding + global) | Paged Attention KV (`prefix_cache`) |
| Qwen 3.8 27B | `aimee-qwen3-8-27b` (`qwen3-8-27b`) | Hybrid Attention + Gated DeltaNet | Attention KV + DeltaNet (`prefix_cache` + `ckpt_store`) |
| Qwen4 35B A3B | `aimee-qwen4-35b-a3b` (`qwen4-35b-a3b`) | Hybrid MoE Attention + Gated DeltaNet + PLE | Attention KV + DeltaNet (`prefix_cache` + `ckpt_store`) |

## Backend Feature Parity (vLLM vs Radiance)

Both backends enforce the same Aimee authority boundary and selection features:

| Capability | vLLM (`serve`) | Radiance (`serve-radiance`) |
|---|---|---|
| Enrolled mTLS thin-client authority check | Yes (fail-closed HTTP 503) | Yes (fail-closed HTTP 503) |
| Store scope (`user`, `kb`, `all`) | `--store` or `memory_store` in `serving.json` (default `all`) | `--store` (default `all`) |
| Token budget (`64..=8192`) | `--limit-tokens` or `max_memory_tokens` in `serving.json` | `--limit-tokens` (default `6144`) |
| Persona & role context | `X-Aimee-Persona` / `X-Aimee-Role` HTTP headers | `X-Aimee-Persona` / `X-Aimee-Role` HTTP headers |
| Prioritized persona/role instructions | Placed at front of native bank | Placed at front of native bank |
| Compacted tool-loop hint fallback | `user` → `assistant` → `tool` → `system` → `session_start` baseline | `user` → `assistant` → `tool` → `system` → `session_start` baseline |
| Multi-bank warm reuse | Prepared cache receipts by `(recipient, serving, source)` | Per-model LRU (`MAX_WARM_BANKS_PER_MODEL = 8`) |

## Running `serve-radiance`

### Option A: Through a Dedicated Model Plugin CLI

Each installed model plugin shares the same `connect-aimee` enrollment for both vLLM and Radiance:

```bash
# Enroll once (reuses your existing Aimee thin-client profile)
aimee-gemma4-12b connect-aimee --aimee-home /absolute/path/to/enrolled-profile

# Serve against a local Radiance instance
aimee-gemma4-12b serve-radiance \
  --listen 127.0.0.1:8001 \
  --radiance-url http://127.0.0.1:8000 \
  --model gemma4-12b \
  --store all \
  --limit-tokens 6144
```

Substitute any supported plugin command (`aimee-gemma4-e2b`, `aimee-gemma4-e4b`, `aimee-gemma4-12b`, `aimee-gemma4-26b`, `aimee-qwen3-8-27b`, or `aimee-qwen4-35b-a3b`). If `--model` is omitted, the plugin defaults to its own adapter ID (e.g. `gemma4-12b`), while any `"model"` field in an incoming `/v1/chat/completions` request overrides the default.

### Option B: Standalone Multi-Model Bridge (`aimee-native`)

When one Radiance server hosts multiple models, run a single `aimee-native serve-radiance` bridge. Bank state is isolated per model ID so concurrent requests across models never collide or evict each other's warm banks:

```bash
aimee-native --root /var/lib/aimee-native serve-radiance \
  --listen 0.0.0.0:8001 \
  --radiance-url http://127.0.0.1:8000 \
  --store all \
  --limit-tokens 6144
```

## Example Radiance Model Configurations (`/etc/smoothllm/radiance.yaml`)

All models require Radiance's named native bank endpoints (`/v1/native/banks`, `/v1/native/banks/delete`, and `native_bank_id` on `/v1/chat/completions`) and `prefix-cache-mib` enabled. Hybrid Attention + Gated DeltaNet models (`qwen3-8-27b`, `qwen4-35b-a3b`) additionally require `checkpoint-policy` and `checkpoint-slots` so Radiance snapshots recurrent state alongside paged KV:

```yaml
server:
  host: 0.0.0.0
  port: 8000

models:
  # Attention-only Gemma4 family (enable prefix-cache-mib)
  gemma4-e2b:
    model: /models/radiance/gemma4-e2b.rad
    kv-cache-dtype: i8
    max-model-len: 32768
    prefix-cache-mib: 1024

  gemma4-e4b:
    model: /models/radiance/gemma4-e4b.rad
    kv-cache-dtype: i8
    max-model-len: 32768
    prefix-cache-mib: 1024

  gemma4-12b:
    model: /models/radiance/gemma4-12b.rad
    kv-cache-dtype: i8
    max-model-len: 65536
    prefix-cache-mib: 2048

  gemma4-26b:
    model: /models/radiance/gemma4-26b-a4b.rad
    kv-cache-dtype: i8
    max-model-len: 65536
    prefix-cache-mib: 2048

  # Hybrid Attention + Gated DeltaNet Qwen family (enable prefix-cache + checkpoints)
  qwen3-8-27b:
    model: /models/radiance/qwen3-8-27b.rad
    kv-cache-dtype: i8
    max-model-len: 65536
    prefix-cache-mib: 4096
    prefix-resume: nearest
    checkpoint-policy: tip-only
    checkpoint-slots: 32

  qwen4-35b-a3b:
    model: /models/radiance/qwen4-35b-a3b-unbound-iq6r-mtp.rad
    tp: 2
    tp-wire: exact
    p2p: on
    ngram-placement: ram
    kv-cache-dtype: i8
    max-model-len: 131072
    prefix-cache-mib: 4096
    prefix-resume: nearest
    checkpoint-policy: tip-only
    checkpoint-slots: 32
```

> **Qualification note:** Only `qwen4-35b-a3b` (`IQ6R` on 2× RX 7900 XTX, Radiance 2.9.0) has recorded bare-metal GPU validation in [docs/radiance-qwen4.md](radiance-qwen4.md). Other model profiles above define the supported integration contract and require hardware-specific qualification before production deployment.

## Adding Another Inference Engine

Both the Rust runtime and Python plugin bridge share a standard engine interface so no engine logic is duplicated across model plugins or client binaries:

- **Rust (`distribution/launcher/src/engine/`)**: Implement `InferenceEngine` in `engine/<name>.rs`, consuming `engine::MemoryPolicy`, `engine::MemoryContext`, `engine::fetch_effective_memory`, and `engine::extract_task_hint`. Both `aimee-native` and `aimee-model-client` dispatch through `engine::run(...)`.
- **Python (`distribution/vllm/aimee_vllm/engines.py`)**: Subclass `EngineClient` and register it with `register_engine(...)`. All dedicated model plugins (`aimee-gemma4-*`, `aimee-qwen*`) consume `aimee_native_runtime.engines` automatically.

