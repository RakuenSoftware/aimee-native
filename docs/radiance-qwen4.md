# Qwen4 native memory with Radiance (`serve-radiance`)

`aimee-native serve-radiance` is a Rust HTTP bridge that sits in front of
**Radiance 2.9.0**. On every chat turn, it fetches Aimee-authorized memory and
instructions over mTLS, warms or reuses a named native bank inside Radiance,
and forwards `/v1/chat/completions` with `native_bank_id`. Memory stays outside
`messages` while Radiance keeps full multi-GPU (`tp=2`) decode speed and SSE
streaming.

For installation, follow [Installation: Path A](install.md#path-a-install-the-multi-engine-launcher-aimee-native).
For all six models on Radiance, see [Radiance guide](radiance.md). This guide
covers the Qwen4-35B-A3B `IQ6R` conversion recipe, Radiance tuning, systemd
setup, and the recorded `.252` bare-metal validation results.

## How the bridge works

```mermaid
flowchart LR
  C["Client / Open WebUI / Aimee"] -->|"POST /v1/chat/completions (no memory in messages)"| B["aimee-native serve-radiance (:8001)"]
  B -->|"1. mTLS POST /v1/native/primitive"| A["Aimee Server (:8743)"]
  A -->|"Instructions + authorized records + revisions"| B
  B -->|"2. POST /v1/native/banks (on miss or revision change)"| R["Radiance 2.9.0 (:8000)"]
  B -->|"3. POST /v1/native/banks/delete (LRU eviction past 8)"| R
  B -->|"4. POST /v1/chat/completions + native_bank_id"| R
  R -->|"Restores Attention KV + DeltaNet state from ckpt_store"| C
```

- **Authority stays with Aimee.** Every chat request calls
  `POST /v1/native/primitive` over mTLS using the enrolled thin-client profile
  (`remote.conf`, `tls/client.crt`, `tls/client.key`, and `remote-ca.pem` when
  pinned). If Aimee denies the request or cannot be reached, `serve-radiance`
  returns HTTP **503** and never reuses stale state.
- **Deterministic bank identity.** `compute_bank_identity` hashes the model
  name, optional trimmed `instructions`, and sorted
  `(owner_id, record_id, record_revision)` tuples into `aimee-<24-hex>`.
  Unchanged working sets reuse the warm bank with zero re-prefill.
- **Per-model LRU of 8 warm banks.** The bridge keeps up to **8** warm banks
  per model in recency order. Before warm reuse it checks
  `GET /v1/native/banks?model=...` so a Radiance restart or manual eviction
  triggers a clean re-warm. Empty recalls return ordinary chat without wiping
  warm banks used by concurrent sessions. Only when a model exceeds 8 warm
  banks does the bridge delete the least-recently-used bank.
- **Persona and role instructions go first.** Incoming `X-Aimee-Persona` and
  `X-Aimee-Role` HTTP headers are forwarded to `/v1/native/primitive`. When
  Aimee returns an `instructions` block, `serve-radiance` places it at the
  front of the bank text ahead of memory records and includes it in the bank
  hash. Default `--limit-tokens` is **6144** (valid range **64** to **8192**)
  so up to 4k tokens of persona/role instructions and recalled records fit
  together.
- **Bounded hints and baseline fallback.** The bridge extracts `task_hint`
  (capped at **1,024** UTF-8 bytes) from the latest non-empty `user` message,
  falling back to `assistant`, `tool`, or `system` for compacted tool loops. If
  that lexical query returns zero records, it issues a session-baseline lookup
  (`session_start: true`) before concluding the working set is empty.
- **Out-of-prompt state in Radiance.** Radiance's `prefix_cache` and
  `ckpt_store` (`ckpt_snap_ok = 1` in `qwen4exp_fp8.cpp`) snapshot both paged
  Attention KV and Gated DeltaNet recurrent state. Chat turns pass only
  `native_bank_id`.

## Radiance named native-bank API

`serve-radiance` targets four endpoints in Radiance (`core/server/oai.h`,
`core/server/oai.cpp`, `core/server/server.h`, `core/server/server.cpp`):

| Endpoint | Purpose | Semantics |
|---|---|---|
| `POST /v1/native/banks` | Prepare and warm a bank | Accepts `{"model", "id", "revision", "text"}`. Encodes `text` with `encode_no_special_spans` (blocking control-token injection), runs a 1-token prefill to populate Attention KV and DeltaNet state, and returns `{"id", "revision", "n_tokens", "warmed": true, "prefill_ms"}`. |
| `GET /v1/native/banks` | List prepared banks | Returns `{"banks": [{"id", "revision", "n_tokens", "prepared_at"}]}` without memory text or tokens. |
| `POST /v1/native/banks/delete` | Evict a bank | Accepts `{"model", "id"}` (also `DELETE /v1/native/banks/:id`). Returns `{"deleted": "<id>"}` or `404`. |
| `POST /v1/chat/completions` | Attach bank by ID | Accepts optional `"native_bank_id": "<id>"`. Fails closed with HTTP **404** if the bank is missing or evicted; otherwise prepends the warmed prefix tokens inside Radiance (deduplicating BOS and shifting `history_end`). |

The bridge also proxies `GET /health`, `GET /v1/health`, and `GET /v1/models`
directly to Radiance.

## Convert Qwen4-35B-A3B for Radiance (`IQ6R` + BF16 n-grams in RAM)

Start from a BF16 safetensors checkpoint (for example
`nokeepai/Qwen4-35B-A3B-Unbound`), not a fused-tensor GGUF.

Choose `IQ6R` (`u6` trellis) over `IQ8R` (`i8` experts) on `gfx1100`. In
Radiance 2.9.0 `libr3d`, `IQ6R` dispatches to `moe_gemm_iqr`, which launches
roughly **1,600** workgroups (1 per active expert by 16-column tile) and
saturates all 96 CUs at `c=1`. Plain `i8` experts (`IQ8R`) dispatch to
`moe_gemm_i8a8` with a fixed sorted-row grid (**8** to **56** workgroups at
`c=1`), which ran roughly **2.2x** slower at `c=1` and fit half as much KV
cache.

### Conversion recipe (`qwen4-35b-a3b-unbound-iq6r-bf16ple.recipe`)

The full 64-line data-free recipe mirrors Radiance's `qwen4-35b-a3b-iq6r`
layout with four main rules:

- **Keep outlier experts in `bf16`.** Retain the 38 high-energy outlier experts
  with `cast dtype=bf16`.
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
ExecStart=/usr/local/bin/aimee-native --root /var/lib/aimee-native serve-radiance --listen 0.0.0.0:8001 --radiance-url http://127.0.0.1:8000 --model qwen4-unbound-iq6r --store all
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
| `--limit-tokens` | `6144` | Token budget requested from Aimee (valid range **64** to **8192**) |
| `--store` | `all` | Memory store scope: `all` (personal + shared KB, degrading to personal-only if no KB is attached), `user` (personal only), or `kb` (shared KB only) |

Point Open WebUI, Aimee, or any OpenAI-compatible client at
`http://<radiance-host>:8001/v1` (or put `smoothllm-wake` in front of `:8001`).

## Bare-metal validation results (`.252`, 2026-12-11)

Measured on AMD Threadripper 3970X, 256 GiB DDR4, 2x RX 7900 XTX (`gfx1100`),
SmoothKernel `7.4.0-rc6-94-smoothkernel-exp-rc6-bore-thinlto`, ROCm
`10.2.0-2`, and Radiance `2.9.0`. These measurements cover the initial
single-bank bridge before the 8-bank LRU and persona/role instruction additions
(which are covered by unit tests in `distribution/launcher/src/engine/radiance.rs`).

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
