# Aimee Native Memory with `llama.cpp` (`serve-llamacpp`)

This guide covers running **all six supported Aimee Native models** on unmodified **`llama.cpp` (`llama-server`)** across CUDA, ROCm, Vulkan, Apple Silicon Metal, and CPU using `serve-llamacpp`.

## How It Works

```mermaid
flowchart LR
  C[Client / Open WebUI / Aimee] -->|"POST /v1/chat/completions (no memory in messages)"| B["aimee-native serve-llamacpp (:8001)"]
  B -->|"1. mTLS POST /v1/native/primitive"| A["Aimee Server (:8743)"]
  A -->|"Authorized records + instructions"| B
  B -->|"2. Cold: warm slot + POST /slots/{id}?action=save"| L["llama-server (:8080)"]
  B -->|"2b. Warm: POST /slots/{id}?action=restore (if switched)"| L
  B -->|"3. POST /v1/chat/completions (id_slot + cache_prompt: true)"| L
```

1. **Authority stays with Aimee:** Every turn re-verifies authority via `POST /v1/native/primitive` over mTLS using the enrolled thin-client profile. If Aimee denies or is unreachable, `serve-llamacpp` fails closed with `HTTP 503`.
2. **Deterministic bank snapshots:** `compute_bank_identity(model, primitive)` produces `aimee-<24-hex>.bin`. Unchanged working sets stay resident in `slot_id` with zero extra RPCs; switching between warm banks restores the saved `.bin` KV + recurrent state without re-prefilling.
3. **LRU eviction:** Up to 8 saved banks per model are retained (`MAX_SAVED_BANKS_PER_MODEL = 8`). Passing `--slot-save-dir` pointing at `llama-server`'s `--slot-save-path` automatically deletes evicted `.bin` snapshots on disk.
4. **Feature parity:** Supports `--store user|kb|all`, `--limit-tokens 64..=8192`, `X-Aimee-Persona` / `X-Aimee-Role` headers, prioritized `instructions`, compacted tool-loop hint fallback, and `session_start` baseline recall.

## 1. Launch `llama-server` with Slot Persistence

Enable `--slot-save-path` so `llama-server` can save and restore KV + recurrent state snapshots:

```bash
mkdir -p -m 0700 /var/lib/aimee-native/slots

llama-server \
  -m /models/gemma4-12b-UD-Q4_K_XL.gguf \
  --alias gemma4-12b \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 32768 \
  --parallel 2 \
  --slot-save-path /var/lib/aimee-native/slots
```

Works with any GGUF checkpoint for `gemma4-e2b`, `gemma4-e4b`, `gemma4-12b`, `gemma4-26b`, `qwen3-8-27b`, or `qwen4-35b-a3b`.

## 2. Launch `serve-llamacpp`

### Option A: Through a Dedicated Model Plugin CLI

```bash
# Enroll once (reuses your existing Aimee thin-client profile)
aimee-gemma4-12b connect-aimee --aimee-home /absolute/path/to/enrolled-profile

# Serve against local llama-server
aimee-gemma4-12b serve-llamacpp \
  --listen 127.0.0.1:8001 \
  --llamacpp-url http://127.0.0.1:8080 \
  --slot-id 0 \
  --slot-save-dir /var/lib/aimee-native/slots \
  --store all \
  --limit-tokens 6144
```

### Option B: Standalone `aimee-native` Binary

```bash
aimee-native --root /var/lib/aimee-native serve-llamacpp \
  --listen 127.0.0.1:8001 \
  --llamacpp-url http://127.0.0.1:8080 \
  --model gemma4-12b \
  --slot-id 0 \
  --slot-save-dir /var/lib/aimee-native/slots \
  --store all
```

Point any OpenAI-compatible client at `http://127.0.0.1:8001/v1` without placing memory text in `messages`.

## Notes on Stock `llama-server` Behavior

- Stock `llama-server` matches cached KV slots by longest common token prefix (`cache_prompt: true`), so `serve-llamacpp` prepends the canonical bank prefix on the internal loopback request to `llama-server` after restoring the slot. Clients never send or receive memory text, and `llama-server` skips prefilling the restored tokens, though `usage.prompt_tokens` includes the cached bank tokens.
- For hybrid Attention + Gated DeltaNet models (`qwen3-8-27b`, `qwen4-35b-a3b`), `llama.cpp` serializes both KV and recurrent states into the saved slot `.bin` file.
