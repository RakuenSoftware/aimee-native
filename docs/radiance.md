# Radiance native memory (`serve-radiance`)

`serve-radiance` connects all eight supported models to **Radiance** over
Radiance's named native-bank endpoints (`/v1/native/banks`), keeping memory out
of `messages` while enforcing the same Aimee mTLS authority boundary as vLLM.

If you have not installed `aimee-native` and enrolled the host yet, start with
[Installation: Path A](install.md#path-a-install-the-multi-engine-launcher-aimee-native).
For the Qwen4-35B-A3B `IQ6R` conversion recipe and `.252` bare-metal
benchmarks, see [Radiance and Qwen4](radiance-qwen4.md).

## Supported models

| Model | Package / adapter ID | Architecture | Native state on Radiance |
|---|---|---|---|
| Gemma4 E2B | `aimee-gemma4-e2b` (`gemma4-e2b`) | Attention + shared KV layers | Paged Attention KV (`prefix_cache`) |
| Gemma4 E4B | `aimee-gemma4-e4b` (`gemma4-e4b`) | Attention + shared KV layers | Paged Attention KV (`prefix_cache`) |
| Gemma4 12B | `aimee-gemma4-12b` (`gemma4-12b`) | Attention (sliding + global) | Paged Attention KV (`prefix_cache`) |
| Gemma4 26B A4B | `aimee-gemma4-26b` (`gemma4-26b`) | MoE Attention (sliding + global) | Paged Attention KV (`prefix_cache`) |
| Qwen 3.8 27B | `aimee-qwen3-8-27b` (`qwen3-8-27b`) | Hybrid Attention + Gated DeltaNet | Attention KV + DeltaNet (`prefix_cache` + `ckpt_store`) |
| Qwen4 35B A3B | `aimee-qwen4-35b-a3b` (`qwen4-35b-a3b`) | Hybrid MoE Attention + Gated DeltaNet + PLE | Attention KV + DeltaNet (`prefix_cache` + `ckpt_store`) |
| Muse Glimmer 1.5 30B | `muse-glimmer-1.5-30b` | Sliding + full Attention (ATEM) | Paged Attention KV + window snapshot (`prefix_cache` + `ckpt_store`) |
| NemoChonk Nano 95B A7B | `nemochonk-nano-95b` | Hybrid MoE + linear state (Mistral Tekken v15) | Paged Attention KV + linear state (`prefix_cache` + `ckpt_store`) |

Bare-metal dual-RX 7900 XTX (`.252`) validation is recorded for:
- `qwen4-35b-a3b` (`IQ6R` on Radiance 2.9.0+, see [Radiance and Qwen4](radiance-qwen4.md)).
- `muse-glimmer-1.5-30b` (`NVFP4` safetensors on Radiance 2.11.0+, `tp=2`, `kv-cache-dtype: fp8`, `format: "atem"`, 96.3% warmed bank prefix-cache hit on Turn 1 / 96.5% on Turn 2).
- `nemochonk-nano-95b` (`MXFP` safetensors on Radiance 2.11.0+, `tp=2`, `placement: expert_tiered`, `RADIANCE_CPU_TAIL=1`, `kv-cache-dtype: fp8`, `format: "mistral"`, 92.9% warmed bank prefix-cache hit on Turn 1 & Turn 2).

The remaining profiles above define the integration contract and require hardware-specific
qualification before production deployment.

## Feature parity with vLLM

| Capability | vLLM (`serve`) | Radiance (`serve-radiance`) |
|---|---|---|
| Enrolled mTLS authority check | Yes (fail-closed HTTP **503**) | Yes (fail-closed HTTP **503**) |
| Store scope (`user`, `kb`, `all`) | `--store` or `memory_store` (default `all`) | `--store` (default `all`) |
| Token budget (`64..=8192`) | `--limit-tokens` or `max_memory_tokens` | `--limit-tokens` (default **6144**) |
| Persona and role headers | `X-Aimee-Persona`, `X-Aimee-Role` | `X-Aimee-Persona`, `X-Aimee-Role` |
| Prioritized instructions | Placed at front of native bank | Placed at front of native bank |
| Compacted tool-loop fallback | `user` -> `assistant` -> `tool` -> `system` -> `session_start` | `user` -> `assistant` -> `tool` -> `system` -> `session_start` |
| Warm bank reuse | Prepared cache receipts by `(recipient, serving, source)` | Per-model LRU (**8** warm banks per model) |

## Run `serve-radiance`

### Standalone multi-model bridge (`aimee-native`)

When one Radiance server hosts several models, run one `aimee-native` bridge.
Bank state is isolated per model ID so concurrent sessions on different models
never evict each other's warm banks:

```sh
aimee-native --root /var/lib/aimee-native serve-radiance \
  --listen 0.0.0.0:8001 \
  --radiance-url http://127.0.0.1:8000 \
  --store all \
  --limit-tokens 6144
```

### Dedicated model plugin CLI

Each installed model plugin shares the same `connect-aimee` enrollment for both
vLLM and Radiance. If `--model` is omitted, the plugin defaults to its own
adapter ID (for example `gemma4-12b`), while any `"model"` field in an incoming
chat request overrides that default:

```sh
aimee-gemma4-12b connect-aimee --aimee-home /absolute/path/to/enrolled-profile

aimee-gemma4-12b serve-radiance \
  --listen 127.0.0.1:8001 \
  --radiance-url http://127.0.0.1:8000 \
  --model gemma4-12b \
  --store all \
  --limit-tokens 6144
```

## Example `/etc/smoothllm/radiance.yaml`

All models require `prefix-cache-mib` and Radiance's named native-bank
endpoints. Hybrid linear-state models (`qwen3-8-27b`, `qwen4-35b-a3b`,
`nemochonk-nano-95b`) and sliding-window models (`muse-glimmer-1.5-30b`) also
require `checkpoint-policy` and `checkpoint-slots` so Radiance snapshots
recurrent or sliding-window state alongside paged KV:

```yaml
server:
  host: 0.0.0.0
  port: 8000

models:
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

  muse-glimmer-1.5-30b:
    model: /models/Muse-Glimmer-1.5-30B-NVFP4
    tp: 2
    kv-cache-dtype: fp8
    vision-tower-placement: ram
    max-model-len: 262144
    max-num-seqs: 4
    prefix-cache-mib: 4096
    prefix-resume: nearest
    checkpoint-policy: geometric-backoff
    checkpoint-slots: 128

  nemochonk-nano-95b:
    model: /models/NemoChonk-Nano-95B-A7B-Preview
    tp: 2
    placement: expert_tiered
    host-pool-mib: 65536
    kv-cache-dtype: fp8
    max-model-len: 262144
    max-num-seqs: 4
    prefix-cache-mib: 4096
    prefix-resume: nearest
    checkpoint-policy: geometric-backoff
    checkpoint-slots: 128
```

## Adding another inference engine

Both runtimes expose one shared engine interface so backend logic is never
duplicated across model plugins:

- **Rust (`distribution/launcher/src/engine/`):** Implement `InferenceEngine`
  in `engine/<name>.rs`, reusing `MemoryPolicy`, `MemoryContext`,
  `fetch_effective_memory`, and `extract_task_hint`. Both `aimee-native` and
  `aimee-model-client` dispatch through `engine::run`.
- **Python (`distribution/vllm/aimee_vllm/engines.py`):** Subclass
  `EngineClient` and register it with `register_engine`. All six model plugins
  consume `aimee_native_runtime.engines` automatically.
