# Qwen4 native memory with Radiance (`serve-radiance`)

`aimee-native serve-radiance` is a Rust HTTP bridge that sits in front of
**Radiance** (**2.9.0+**). On every chat turn, it fetches Aimee-authorized
instructions, memory, and optional Native CLI tools over mTLS, warms or reuses
a deterministic static Slot 0+1 bank inside Radiance, attaches turn-specific
Slot 2 memory ephemerally at the request tail, and forwards
`/v1/chat/completions` with `native_bank_id`. Radiance keeps full multi-GPU
(`tp=2`) decode speed and SSE streaming.

For installation, follow [Installation: Path A](install.md#path-a-install-the-multi-engine-launcher-aimee-native).
For all **8** models on Radiance, see [Radiance guide](radiance.md). This guide
covers the Qwen4-35B-A3B `IQ6R` conversion recipe, Radiance tuning, systemd
setup, and the preserved `.252` bare-metal validation record.

## How the bridge works

```mermaid
flowchart LR
  C["Client / Open WebUI / Aimee"] -->|"POST /v1/chat/completions (no memory in messages)"| B["aimee-native serve-radiance (:8001)"]
  B -->|"1. mTLS POST /v1/native/primitive (+ optional /v1/native/tools)"| A["Aimee Server (:8743)"]
  A -->|"Slot 0 instructions + Slot 1 tools + Slot 2 records"| B
  B -->|"2. POST /v1/native/banks (aimee-static-..., pin_qsa=true on miss)"| R["Radiance (:8000)"]
  B -->|"3. POST /v1/native/banks/delete (LRU eviction past 8)"| R
  B -->|"4. POST /v1/chat/completions + native_bank_id + ephemeral Slot 2 tail"| R
  R -->|"Restores Attention KV + DeltaNet state from ckpt_store"| C
```

- **Static Slot 0+1 bank, ephemeral Slot 2 tail.** `compute_static_bank_identity`
  hashes `static-v1`, the model name, trimmed Slot 0 `instructions`, and Slot 1
  `tool_bank_digest` into `aimee-static-<20-hex>`. Dynamic Slot 2 memory and
  prefetch lines attach to the current request tail as `<aimee-memory>` so
  recalled facts changing between turns never churn `native_bank_id` or bust
  the conversation's KV and DeltaNet prefix cache. See
  [Architecture](architecture.md#three-slot-native-layout-static-prefix-and-ephemeral-tail).
- **Authority and graceful degradation.** Every chat turn checks
  `POST /v1/native/primitive` over mTLS using the enrolled thin-client profile
  (`remote.conf`, `tls/client.crt`, `tls/client.key`, and `remote-ca.pem` when
  pinned). If Aimee is unreachable, the bridge omits Slot 2 recall and reuses
  any cached static Slot 0+1 bank rather than blocking local inference or
  injecting unverified memory. If Radiance itself fails bank preparation, the
  bridge returns HTTP **502**.
- **Per-model LRU of 8 warm banks.** The bridge retains up to **8** warm static
  banks per model in recency order. Before warm reuse it checks
  `GET /v1/native/banks?model=...` so a Radiance restart or manual eviction
  triggers a clean re-warm. Empty recalls never wipe warm banks used by
  concurrent sessions. Only when a model exceeds **8** warm banks does the
  bridge evict the least-recently-used bank.
- **Qwen4 `pin_qsa` and Native CLI tools.** For any model ID containing
  `"qwen4"`, `serve-radiance` sets `"pin_qsa": true` when preparing banks.
  Passing `--native-tools` enables Slot 1 CLI tool definitions (`QwenXml`
  dialect), triggered EBNF grammar (`<tool_call>`), and the bounded hybrid
  in-runtime read/write loop (see [Native CLI tools](native-tools.md)).
- **Bounded hints, context forwarding, and baseline fallback.** The bridge
  forwards `X-Aimee-Persona`, `X-Aimee-Role`, `X-Aimee-Project`,
  `X-Aimee-Workspace`, and `X-Aimee-Cwd` (inferring missing project/cwd from
  working-directory lines in messages). It extracts `task_hint` (capped at
  **1,024** UTF-8 bytes) from the latest non-empty `user` message, falling back
  to `assistant`, `tool`, `system`, or `prompt`, then issues
  `session_start: true` if the lexical query returns zero records.
- **Out-of-prompt state in Radiance.** Radiance's `prefix_cache` and
  `ckpt_store` (`ckpt_snap_ok = 1` in `qwen4exp_fp8.cpp`) snapshot both paged
  Attention KV and Gated DeltaNet recurrent state for the warmed bank.

## Radiance named native-bank API

`serve-radiance` targets four endpoints in Radiance (`core/server/oai.h`,
`core/server/oai.cpp`, `core/server/server.h`, `core/server/server.cpp`):

| Endpoint | Purpose | Semantics |
|---|---|---|
| `POST /v1/native/banks` | Prepare and warm a bank | Accepts `{"model", "id", "revision", "text", "pin_qsa"}`. Encodes `text` with `encode_no_special_spans` (blocking control-token injection), runs a 1-token prefill to populate Attention KV and DeltaNet state, and returns `{"id", "revision", "format", "n_tokens", "warmed": true, "prefill_ms"}`. |
| `GET /v1/native/banks` | List prepared banks | Returns `{"banks": [{"id", "revision", "n_tokens", "prepared_at"}]}` without memory text or tokens. |
| `POST /v1/native/banks/delete` | Evict a bank | Accepts `{"model", "id"}` (also `DELETE /v1/native/banks/:id`). Returns `{"deleted": "<id>"}` or `404`. |
| `POST /v1/chat/completions` | Attach bank by ID | Accepts optional `"native_bank_id": "<id>"`. Fails closed with HTTP **404** if the bank is missing or evicted; otherwise prepends the warmed prefix tokens inside Radiance (deduplicating BOS and shifting `history_end`). |

The bridge also proxies `GET /health`, `GET /v1/health`, and `GET /v1/models`
directly to Radiance, and serves live tool/cache counters on
`GET /v1/native/telemetry`.

## Convert Qwen4-35B-A3B for Radiance (`IQ6R` + BF16 n-grams in RAM)

Start from a BF16 safetensors checkpoint (for example
`nokeepai/Qwen4-35B-A3B-Unbound`), not a fused-tensor GGUF.

Choose `IQ6R` (`u6` trellis) over `IQ8R` (`i8` experts) on `gfx1100`. In
Radiance 2.9.0 `libr3d`, `IQ6R` dispatches to `moe_gemm_iqr`, which launches
roughly **1,600** workgroups (1 per active expert by 16-column tile) and
saturates all **96** CUs at `c=1`. Plain `i8` experts (`IQ8R`) dispatch to
`moe_gemm_i8a8` with a fixed sorted-row grid (**8** to **56** workgroups at
`c=1`), which ran roughly **2.2x** slower at `c=1` and fit half as much KV
cache.

### Conversion recipe (`qwen4-35b-a3b-unbound-iq6r-bf16ple.recipe`)

The full 64-line data-free recipe mirrors Radiance's `qwen4-35b-a3b-iq6r`
layout with four main rules:

- **Keep outlier experts in `bf16`.** Retain the **38** high-energy outlier
  experts with `cast dtype=bf16`.
- **Quantize routed experts to `u6` trellis:**
  ```text
  blk.*.ffn_gate_up_exps.*.weight  gptq codes=u6 tcq=16 tcq_code=mad tcq_rows=128 block=1x* scale=f32 transform=fwht128 tcq_gain=1.24
  blk.*.ffn_down_exps.*.weight     gptq codes=u6 tcq=16 tcq_code=mad tcq_rows=128 block=1x* scale=f32 transform=fwht128 tcq_gain=1.24
  ```
- **Quantize trunk linears, shared experts, `ple_key`/`ple_value`, and MTP
  layer `blk.40` to rotated `i8`:**
  `rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search`.
- **Keep hyper-connections and PLE n-grams in `bf16`** so
  `ngram-placement: ram` serves them from host memory:
  ```text
  *_hc_down.weight                 cast dtype=bf16
  *_hc_up.weight                   cast dtype=bf16
  mtp.draft_head.weight            rtn  codes=u2 zero=u8 group=128 scale=f16
  output.weight                    rtn  codes=i8 group=128 scale=bf16 clamp=sym rule=search
  blk.*.ple_ngram.weight           cast dtype=bf16
  ```

### Convert and auto-tune

```sh
# Convert BF16 safetensors to .rad across both GPUs (~33 min on 2x RX 7900 XTX, 67.43 GiB output)
rad-convert /opt/bench/models/qwen4-35b-a3b-unbound-bf16 \
  --recipe /opt/bench/models/radiance/qwen4-35b-a3b-unbound-iq6r-bf16ple.recipe \
  --kv-cache-dtype i8 --max-ctx 131072 --max-tok 6144 --max-spec 6 \
  --gpus 0,1 --no-error \
  -o /opt/bench/models/radiance/qwen4-35b-a3b-unbound-iq6r-mtp.rad

# Auto-tune libr3d kernels for tp=2, i8 KV (~10 min; +6% c=1 and c=4 throughput)
rad-tune -m /opt/bench/models/radiance/qwen4-35b-a3b-unbound-iq6r-mtp.rad \
  --tp 2 --kv-cache-dtype i8 --max-ctx 131072 --max-seqs 8 --max-tok 6144 \
  --num-speculative-tokens 6 --tp-wire exact

# Optional decode win for the i8 MTP layer (blk.40): switch moe_gemm_i8a8 to mrows=8,wv=4
sed -i 's/mrows=16,wv=8/mrows=8,wv=4/g' /opt/radiance/share/radiance/tune/gfx1100-x2-AMD_Radeon_RX_7900_XTX.tune
```

### Radiance configuration (`/etc/smoothllm/radiance.yaml`)

```yaml
server:
  host: 0.0.0.0
  port: 8000

models:
  qwen4-unbound-iq6r:
    model: /opt/bench/models/radiance/qwen4-35b-a3b-unbound-iq6r-mtp.rad
    tp: 2
    tp-wire: exact
    p2p: on
    ngram-placement: ram
    kv-cache-dtype: i8
    max-model-len: 131072
    max-num-seqs: 8
    max-num-batched-tokens: 6144
    num-speculative-tokens: 6
    draft-window: fixed
    draft-depth: adaptive
    draft-depth-load: on
    draft-coupling: on
    prefix-cache-mib: 4096
    prefix-resume: nearest
    checkpoint-policy: tip-only
    checkpoint-slots: 32
```

On dual 24 GiB RX 7900 XTX (`tp=2`), this places **13.57 GiB** of weights per
card in VRAM, **38.15 GiB** of BF16 n-grams in host RAM, and **6.72 GiB** of
`i8` KV cache per card (**1,048,708** tokens, or 8 concurrent 128k slots).

## Run `serve-radiance` as a systemd service

After completing [Installation: Path A](install.md#path-a-install-the-multi-engine-launcher-aimee-native),
install `/etc/systemd/system/aimee-native-radiance.service`:

```ini
[Unit]
Description=Aimee Native Memory Bridge for Radiance (Qwen4)
After=network-online.target radiance.service
Wants=network-online.target radiance.service

[Service]
Type=simple
ExecStart=/usr/local/bin/aimee-native --root /var/lib/aimee-native serve-radiance --listen 0.0.0.0:8001 --radiance-url http://127.0.0.1:8000 --model qwen4-unbound-iq6r --store all --native-tools
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

Enable and start the service:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now aimee-native-radiance.service
```

### CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--listen` | `127.0.0.1:8001` | Listen address for OpenAI-compatible HTTP ingress |
| `--radiance-url` | `http://127.0.0.1:8000` | Upstream Radiance base URL |
| `--model` | none | Fallback model name when omitted from a chat request body |
| `--limit-tokens` | `6144` | Token budget requested from Aimee (**64** to **8192**) |
| `--store` | `all` | Memory store scope: `all` (personal + shared KB, degrading to personal-only if no KB is attached), `user` (personal only), or `kb` (shared KB only) |
| `--native-tools` | `false` | Enable Slot 1 Native CLI Tool Bank (`/v1/native/tools`) and hybrid `[R]`/`[W]` loop |
| `--native-budget-tokens` | `16384` | Combined token ceiling across Slots 0, 1, and 2 (minimum **512**) |

Point Open WebUI, Aimee, or any OpenAI-compatible client at
`http://<radiance-host>:8001/v1` (or put `smoothllm-wake` in front of `:8001`).

## Bare-metal validation results (`.252`, 2026-12-11)

Measured on AMD Threadripper 3970X, 256 GiB DDR4, 2x RX 7900 XTX (`gfx1100`),
SmoothKernel `7.4.0-rc6-94-smoothkernel-exp-rc6-bore-thinlto`, ROCm
`10.2.0-2`, and Radiance `2.9.0`. This preserved record covers the initial
single-bank bridge (prior to the 8-bank LRU, Slot 0+1 static / Slot 2 tail
split, graceful authority degradation, and `--native-tools`, which are covered
by unit tests in `distribution/launcher/src/engine/` and `native_tools.rs`).

### End-to-end native-memory protocol (7/7 pass)

| Check | Result | Detail |
|---|---|---|
| `connect-aimee` mTLS enrollment | **PASS** | Mutual TLS, pinned server certificate, and bearer auth verified |
| Rev-1 cold prepare and out-of-prompt recall | **PASS** | `284.3 tok/s`, zero memory in `messages`, synthetic facts recalled verbatim |
| Rev-1 warm reuse (same bank ID) | **PASS** | `256.3 tok/s`, warmed bank reused without re-prefill |
| Rev-2 update and rev-1 eviction | **PASS** | Prepared new bank, evicted rev-1 (`1` active bank), recalled updated fact |
| SSE streaming (`stream: true`) | **PASS** | `32` SSE chunks streamed cleanly with `native_bank_id` |
| Empty memory working set | **PASS** | Evicted bank (`0` active) and served ordinary text-only chat |
| Aimee authority denial (`HTTP 403`) | **PASS** | Failed closed with HTTP **503** instead of serving stale memory |

### Steady-state throughput (`qwen4-unbound-iq6r`, `max_tokens=512`, `8x128k`)

| Concurrency | Aggregate `tok/s` | Per-slot `tok/s` |
|---|---:|---:|
| `c=1` | `194.0 tok/s` | `196.0 tok/s` |
| `c=2` | `324.0 tok/s` | `168.6 tok/s` |
| `c=4` | `516.1 tok/s` | `137.5 tok/s` |
| `c=8` | **`704.8 tok/s`** | `96.1 tok/s` |
