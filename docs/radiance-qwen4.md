# Qwen4 Native Memory with Radiance (`serve-radiance`)

This guide documents how to run **Qwen4-35B-A3B** (hybrid Attention + Gated DeltaNet + PLE n-grams + `1207` MTP) on **Radiance `2.9.0`** with **Aimee Native Memory** (`aimee-native serve-radiance`), keeping personal memory outside the chat prompt while preserving full multi-GPU (`tp=2`) Radiance decode speed.

## Architecture

```mermaid
flowchart LR
  C[Client / Open WebUI / Aimee] -->|"POST /v1/chat/completions (no memory in messages)"| B["aimee-native serve-radiance (:8001)"]
  B -->|"1. mTLS POST /v1/native/primitive"| A["Aimee Server (:8743)"]
  A -->|"Authorized records + revisions"| B
  B -->|"2. POST /v1/native/banks (on cold / rev change)"| R["Radiance 2.9.0 (:8000)"]
  B -->|"3. POST /v1/native/banks/delete (evict superseded)"| R
  B -->|"4. POST /v1/chat/completions + native_bank_id"| R
  R -->|"Restores Attention KV + DeltaNet state from ckpt_store"| C
```

1. **Authority stays with Aimee:** On every turn, `aimee-native serve-radiance` re-verifies source authority via `POST /v1/native/primitive` over mTLS using the enrolled thin-client profile (`remote.conf`, `tls/client.crt`, `tls/client.key`, `remote-ca.pem`). If Aimee denies or is unreachable, `serve-radiance` fails closed with `HTTP 503` and never reuses stale memory.
2. **Deterministic bank identity:** `compute_bank_identity(model, primitive)` hashes `(model, sorted(owner_id, record_id, record_revision))` into `aimee-<24-hex>`. Unchanged working sets reuse the warmed Radiance bank with zero re-prefill; revision changes prepare a new bank and evict the old one.
3. **Out-of-prompt native state in Radiance:** Radiance's `prefix_cache` + `ckpt_store` (`ckpt_snap_ok = 1` in `qwen4exp_fp8.cpp`) snapshots both paged Attention KV and Gated DeltaNet recurrent state. Chat turns pass only `native_bank_id` — no memory text is sent in `messages`.

---

## 1. Radiance Named Native Bank API

`serve-radiance` targets four endpoints in Radiance (`core/server/oai.h`, `core/server/oai.cpp`, `core/server/server.h`, `core/server/server.cpp`):

| Endpoint | Purpose | Semantics |
|---|---|---|
| `POST /v1/native/banks` | Prepare & warm a named bank | Accepts `{"model", "id", "revision", "text"}`. Wraps `text` with `encode_no_special_spans` (immune to control-token injection), runs a 1-token prefill to populate Attention KV + DeltaNet state in `prefix_cache`/`ckpt_store`, and returns `{"id", "revision", "n_tokens", "warmed": true, "prefill_ms"}`. |
| `GET /v1/native/banks` | List prepared banks | Returns `{"banks": [{"id", "revision", "n_tokens", "prepared_at"}]}` — never returns memory text or tokens. |
| `POST /v1/native/banks/delete` | Evict a bank | Accepts `{"model", "id"}` (also `DELETE /v1/native/banks/:id`). Returns `{"deleted": "<id>"}` or `404`. |
| `POST /v1/chat/completions` | Attach bank by ID | Accepts optional `"native_bank_id": "<id>"`. Fails closed with `HTTP 404` if the bank is missing or evicted; otherwise prepends the bank's warmed prefix tokens inside Radiance (deduplicating BOS and shifting `history_end`) so the engine restores KV + DeltaNet state directly. |

---

## 2. Converting Qwen4-35B-A3B BF16 for Radiance (`IQ6R` + BF16 N-grams in RAM)

Use a BF16 safetensors checkpoint (for example `nokeepai/Qwen4-35B-A3B-Unbound`) rather than a fused-tensor GGUF.

> **Why `IQ6R` (`u6` trellis) instead of `IQ8R` (`i8` experts) on `gfx1100`:**
> In Radiance `2.9.0` `libr3d`, `IQ6R` (`u6` trellis) dispatches to `moe_gemm_iqr`, which launches ~1,600 workgroups (1 per active expert × 16-col tile) and saturates all 96 CUs at `c=1`. Plain `i8` experts (`IQ8R`) dispatch to `moe_gemm_i8a8`, which launches a fixed sorted-row grid (`8–56` workgroups at `c=1`), running ~2.2× slower at `c=1` and fitting half as much KV cache.

### Recipe (`qwen4-35b-a3b-unbound-iq6r-bf16ple.recipe`)

Key rules (full 64-line recipe mirrors Radiance's `qwen4-35b-a3b-iq6r` layout, data-free):

- Keep the 38 high-energy outlier experts in `bf16` (`cast dtype=bf16`).
- Quantize main routed experts (`blk.*.ffn_gate_up_exps.*.weight`, `blk.*.ffn_down_exps.*.weight`) with data-free `u6` trellis:
  ```text
  blk.*.ffn_gate_up_exps.*.weight  gptq codes=u6 tcq=16 tcq_code=mad tcq_rows=128 block=1x* scale=f32 transform=fwht128 tcq_gain=1.24
  blk.*.ffn_down_exps.*.weight     gptq codes=u6 tcq=16 tcq_code=mad tcq_rows=128 block=1x* scale=f32 transform=fwht128 tcq_gain=1.24
  ```
- Quantize trunk linears, shared experts, `ple_key`/`ple_value`, and MTP layer `blk.40` to rotated `i8` (`rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search`).
- Keep hyper-connections and **PLE n-grams in `bf16`** (so `ngram-placement: ram` serves them from host RAM):
  ```text
  *_hc_down.weight                 cast dtype=bf16
  *_hc_up.weight                   cast dtype=bf16
  mtp.draft_head.weight            rtn  codes=u2 zero=u8 group=128 scale=f16
  output.weight                    rtn  codes=i8 group=128 scale=bf16 clamp=sym rule=search
  blk.*.ple_ngram.weight           cast dtype=bf16
  ```

### Convert & Tune

```bash
# Convert BF16 safetensors -> .rad across both GPUs (~33 min on 2x RX 7900 XTX, 67.43 GiB output)
rad-convert /opt/bench/models/qwen4-35b-a3b-unbound-bf16 \
  --recipe /opt/bench/models/radiance/qwen4-35b-a3b-unbound-iq6r-bf16ple.recipe \
  --kv-cache-dtype i8 --max-ctx 131072 --max-tok 6144 --max-spec 6 \
  --gpus 0,1 --no-error \
  -o /opt/bench/models/radiance/qwen4-35b-a3b-unbound-iq6r-mtp.rad

# Auto-tune libr3d kernels for tp=2, i8 KV (~10 min; +6% c=1/c=4 throughput)
rad-tune -m /opt/bench/models/radiance/qwen4-35b-a3b-unbound-iq6r-mtp.rad \
  --tp 2 --kv-cache-dtype i8 --max-ctx 131072 --max-seqs 8 --max-tok 6144 \
  --num-speculative-tokens 6 --tp-wire exact

# Optional decode win for the i8 MTP layer (blk.40): switch moe_gemm_i8a8 from mrows=16,wv=8 to mrows=8,wv=4
sed -i 's/mrows=16,wv=8/mrows=8,wv=4/g' /opt/radiance/share/radiance/tune/gfx1100-x2-AMD_Radeon_RX_7900_XTX.tune
```

### Radiance Configuration (`/etc/smoothllm/radiance.yaml`)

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

On dual 24 GiB RX 7900 XTX (`tp=2`), this holds `13.57 GiB/card` weights (100% resident in VRAM), `38.15 GiB` BF16 n-grams in host RAM, and `6.72 GiB/card` `i8` KV cache (**`1,048,708` tokens = `8 × 128k` simultaneously**).

---

## 3. Build, Enroll, and Run `aimee-native serve-radiance`

### Build the launcher binary

```bash
cd distribution/launcher
cargo test radiance
cargo build --release --bin aimee-native
sudo install -m 0755 target/release/aimee-native /usr/local/bin/aimee-native
```

### Enroll the inference host with Aimee

1. In Aimee (**Settings → Clients**), create a thin-client invitation.
2. On the Radiance host (`.252`), enroll the thin client and connect `aimee-native`:

```bash
aimee remote set https://<aimee-host>:8743 <bearer_token>
aimee remote status

sudo mkdir -p -m 0700 /var/lib/aimee-native
sudo aimee-native --root /var/lib/aimee-native connect-aimee --aimee-home /root/.config/aimee
```

### Systemd unit (`/etc/systemd/system/aimee-native-radiance.service`)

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

`--store` controls which Aimee memory store `/v1/native/primitive` queries: `all` (default — merges personal + general/peer KB memory, degrading cleanly to personal-only when no peer KB is attached), `user` (personal only), or `kb` (general/shared KB only).

Enable once enrolled:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now aimee-native-radiance.service
```

Point Open WebUI or any OpenAI-compatible client at `http://<radiance-host>:8001/v1` (or through your `smoothllm-wake` proxy targeting `:8001`) to serve `qwen4-unbound-iq6r` with automatic Aimee native memory.

---

## 4. Bare-Metal Validation Results (`.252`, 2026-12-11)

Hardware: AMD Threadripper 3970X, 256 GiB DDR4, 2× RX 7900 XTX (`gfx1100`), SmoothKernel `7.4.0-rc6-94-smoothkernel-exp-rc6-bore-thinlto`, ROCm `10.2.0-2`, Radiance `2.9.0`.

### End-to-End Native Memory Protocol (7/7 PASS)

| Check | Result | Detail |
|---|---|---|
| `connect-aimee` mTLS enrollment | **PASS** | Mutual TLS + pinned server cert + bearer auth verified |
| Rev-1 cold prepare + out-of-prompt recall | **PASS** | `284.3 tok/s`, zero memory in `messages`, recalled synthetic facts verbatim |
| Rev-1 warm reuse (same bank ID) | **PASS** | `256.3 tok/s`, reused warmed bank without re-preparing |
| Rev-2 update + rev-1 eviction | **PASS** | Prepared new bank, evicted rev-1 (`1` active bank), recalled updated fact |
| SSE streaming (`stream: true`) | **PASS** | `32` SSE chunks streamed cleanly with `native_bank_id` |
| Empty memory working set | **PASS** | Evicted bank (`0` active) and served ordinary text-only chat |
| Aimee authority denial (`HTTP 403`) | **PASS** | Fail-closed **`HTTP 503`** (never answers with stale memory) |

### Steady-State Throughput (`qwen4-unbound-iq6r`, `max_tokens=512`, `8×128k`)

| Concurrency | Aggregate `tok/s` | Per-slot `tok/s` |
|---|---:|---:|
| `c=1` | `194.0 tok/s` | `196.0 tok/s` |
| `c=2` | `324.0 tok/s` | `168.6 tok/s` |
| `c=4` | `516.1 tok/s` | `137.5 tok/s` |
| `c=8` | **`704.8 tok/s`** | `96.1 tok/s` |
