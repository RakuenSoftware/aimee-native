# Radiance native memory (`serve-radiance`)

`serve-radiance` connects all **8** supported models to **Radiance** over
Radiance's named native-bank endpoints (`/v1/native/banks`). Static persona
instructions (**Slot 0**) and optional Native CLI tool definitions (**Slot 1**)
warm once into an immutable Radiance bank (`aimee-static-<20-hex>`), while
turn-specific memory and prefetch context (**Slot 2**) attach ephemerally at
the tail of the current request so KV and recurrent prefix caches stay warm
across turns.

If you have not installed `aimee-native` and enrolled the host yet, start with
[Installation: Path A](install.md#path-a-install-the-multi-engine-launcher-aimee-native).
For the Qwen4-35B-A3B `IQ6R` conversion recipe and `.252` bare-metal
benchmarks, see [Radiance and Qwen4](radiance-qwen4.md).

## How `serve-radiance` works

```mermaid
sequenceDiagram
  participant C as Client
  participant B as aimee-native serve-radiance (:8001)
  participant A as Aimee Server (:8743)
  participant R as Radiance (:8000)

  C->>B: POST /v1/chat/completions
  B->>A: mTLS POST /v1/native/primitive (+ optional /v1/native/tools)
  A-->>B: Slot 0 instructions + Slot 1 tools + Slot 2 records/prefetch
  B->>R: GET /v1/native/banks?model=... (if static bank cached locally)
  opt Static bank cold or evicted
    B->>R: POST /v1/native/banks (aimee-static-..., pin_qsa=true for qwen4)
    opt Model exceeds 8 warm banks
      B->>R: POST /v1/native/banks/delete (LRU eviction)
    end
  end
  B->>R: POST /v1/chat/completions (native_bank_id + ephemeral Slot 2 tail)
  opt --native-tools active and model emits pure [R]/[W] aimee_cli calls
    B->>A: Parallel POST /v1/commands/* or /v1/memory/store (up to max_hops)
    B->>R: Next hop with observations appended
  end
  R-->>C: Response or SSE stream
```

## Supported models

| Model | Package / adapter ID | Architecture | Tool dialect | Native state on Radiance |
|---|---|---|---|---|
| Gemma4 E2B | `aimee-gemma4-e2b` (`gemma4-e2b`) | Attention + shared KV layers | `Gemma4` | Paged Attention KV (`prefix_cache`) |
| Gemma4 E4B | `aimee-gemma4-e4b` (`gemma4-e4b`) | Attention + shared KV layers | `Gemma4` | Paged Attention KV (`prefix_cache`) |
| Gemma4 12B | `aimee-gemma4-12b` (`gemma4-12b`) | Sliding + global Attention | `Gemma4` | Paged Attention KV (`prefix_cache`) |
| Gemma4 26B A4B | `aimee-gemma4-26b` (`gemma4-26b`) | MoE sliding + global Attention | `Gemma4` | Paged Attention KV (`prefix_cache`) |
| Qwen 3.8 27B | `aimee-qwen3-8-27b` (`qwen3-8-27b`) | Hybrid Attention + Gated DeltaNet | `QwenXml` | Attention KV + DeltaNet (`prefix_cache` + `ckpt_store`) |
| Qwen4 35B A3B | `aimee-qwen4-35b-a3b` (`qwen4-35b-a3b`) | Hybrid MoE Attention + GDN + PLE | `QwenXml` | Attention KV + DeltaNet + `pin_qsa` (`prefix_cache` + `ckpt_store`) |
| Muse Glimmer 1.5 30B | `aimee-muse-glimmer-1-5-30b` (`muse-glimmer-1.5-30b`) | Sliding + full Attention (ATEM) | `MuseAtem` | Paged Attention KV + window snapshot (`prefix_cache` + `ckpt_store`) |
| NemoChonk Nano 95B A7B | `aimee-nemochonk-nano-95b` (`nemochonk-nano-95b`) | Hybrid MoE + linear state (Tekken v15) | `MistralTekken` | Paged Attention KV + linear state (`prefix_cache` + `ckpt_store`) |

Bare-metal dual-RX 7900 XTX (`.252`) validation is recorded for three profiles:

- **Qwen4 35B A3B (`qwen4-35b-a3b`):** `IQ6R` on Radiance **2.9.0+**; see
  [Radiance and Qwen4](radiance-qwen4.md). `serve-radiance` sets
  `"pin_qsa": true` automatically when the model ID contains `"qwen4"`.
- **Muse Glimmer 1.5 30B (`muse-glimmer-1.5-30b`):** `NVFP4` safetensors on
  Radiance **2.11.0+**, `tp=2`, `kv-cache-dtype: fp8`, `format: "atem"`.
  Measured **96.3%** warmed bank prefix-cache hit on Turn 1 and **96.5%** on
  Turn 2.
- **NemoChonk Nano 95B A7B (`nemochonk-nano-95b`):** `MXFP` safetensors on
  Radiance **2.11.0+**, `tp=2`, `placement: expert_tiered`,
  `RADIANCE_CPU_TAIL=1`, `kv-cache-dtype: fp8`, `format: "mistral"`. Measured
  **92.9%** warmed bank prefix-cache hit on Turn 1 and Turn 2.

The remaining profiles define the integration contract and require
hardware-specific qualification before production deployment.

## Feature comparison with vLLM

| Capability | vLLM (`serve`) | Radiance (`serve-radiance`) |
|---|---|---|
| Enrolled mTLS authority check | Yes, fails closed (**HTTP 503**) | Yes; degrades without Slot 2 recall on outage (reuses cached static Slot 0+1 if warm) |
| Static/ephemeral 3-slot split | Single prepared bank (`instructions` first, up to **32** items) | Immutable Slot 0+1 bank (`aimee-static-<20-hex>`) + ephemeral Slot 2 `<aimee-memory>` tail |
| Native CLI tool bank (`--native-tools`) | Not enabled in vLLM broker | Supported (`--native-tools`, `--native-budget-tokens`, 5 dialects, hybrid loop) |
| Store scope (`user`, `kb`, `all`) | `--store` or `memory_store` (default `all`) | `--store` (default `all`) |
| Token budget (`64..=8192`) | `--limit-tokens` or `max_memory_tokens` (default **1,024**) | `--limit-tokens` (default **6,144**) |
| Context headers and inference | `X-Aimee-Persona`, `X-Aimee-Role` | `X-Aimee-Persona`, `X-Aimee-Role`, `X-Aimee-Project`, `X-Aimee-Workspace`, `X-Aimee-Cwd`, plus message path inference |
| Compacted tool-loop fallback | `user` -> `assistant` -> `tool` -> `system` -> `session_start` | `user` -> `assistant` -> `tool` -> `system` -> `prompt` -> `session_start` |
| Warm bank reuse | Prepared cache receipts by `(recipient, serving, source)` | Per-model LRU (**8** warm static banks per model) |
| Live telemetry | Worker telemetry counters | `GET /v1/native/telemetry` |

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
  --limit-tokens 6144 \
  --native-tools \
  --native-budget-tokens 16384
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

### CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--listen` | `127.0.0.1:8001` | OpenAI-compatible HTTP ingress address |
| `--radiance-url` | `http://127.0.0.1:8000` | Upstream Radiance base URL |
| `--model` | none | Fallback model ID when omitted from a chat request body |
| `--limit-tokens` | `6144` | Token budget requested from `/v1/native/primitive` (**64..=8192**) |
| `--store` | `all` | Memory store scope: `all`, `user`, or `kb` |
| `--native-tools` | `false` | Enable Slot 1 Native CLI Tool Bank and hybrid `[R]`/`[W]` loop |
| `--native-budget-tokens` | `16384` | Combined token ceiling across Slots 0, 1, and 2 (minimum **512**) |

## Example `/etc/smoothllm/radiance.yaml`

All models require `prefix-cache-mib` and Radiance's named native-bank
endpoints. Hybrid linear-state models (`qwen3-8-27b`, `qwen4-35b-a3b`,
`nemochonk-nano-95b`) and sliding-window models (`muse-glimmer-1.5-30b`) also
require `checkpoint-policy` and `checkpoint-slots` so Radiance snapshots
recurrent or sliding-window state alongside paged KV. For `nemochonk-nano-95b`
with `placement: expert_tiered`, set `RADIANCE_CPU_TAIL=1` in the Radiance
service environment.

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

## Related guides

- **Qwen4 `IQ6R` conversion and `.252` benchmarks:**
  [Radiance and Qwen4](radiance-qwen4.md)
- **Three-slot layout and prefix-cache stability controls:**
  [Architecture](architecture.md)
- **Native CLI tools, five dialects, and telemetry:**
  [Native CLI tools](native-tools.md)
- **Adding another inference engine:** [Development](development.md#adding-an-inference-engine-or-model-dialect)
