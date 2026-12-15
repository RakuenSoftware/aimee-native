# `llama.cpp` native memory (`serve-llamacpp`)

`serve-llamacpp` connects all six supported models to unmodified
**`llama.cpp` (`llama-server`)** across CUDA, ROCm, Vulkan, Apple Silicon
Metal, and CPU using slot state persistence.

If you have not installed `aimee-native` and enrolled the host yet, start with
[Installation: Path A](install.md#path-a-install-the-multi-engine-launcher-aimee-native).

## How it works

```mermaid
flowchart LR
  C["Client / Open WebUI / Aimee"] -->|"POST /v1/chat/completions (no memory in messages)"| B["aimee-native serve-llamacpp (:8001)"]
  B -->|"1. mTLS POST /v1/native/primitive"| A["Aimee Server (:8743)"]
  A -->|"Authorized records + instructions"| B
  B -->|"2. Cold: warm slot + POST /slots/{id}?action=save"| L["llama-server (:8080)"]
  B -->|"2b. Warm: POST /slots/{id}?action=restore (if switched)"| L
  B -->|"3. POST /v1/chat/completions (id_slot + cache_prompt: true)"| L
```

- **Authority stays with Aimee.** Every turn rechecks
  `POST /v1/native/primitive` over mTLS using the enrolled thin-client profile.
  If Aimee denies the request or cannot be reached, `serve-llamacpp` returns
  HTTP **503**.
- **Deterministic bank snapshots.** `compute_bank_identity` hashes the model,
  optional instructions, and sorted record versions into `aimee-<24-hex>.bin`.
  Unchanged working sets stay resident in `slot_id` with zero extra RPCs;
  switching between warm banks restores the saved `.bin` KV and recurrent state
  without re-prefilling.
- **Per-model LRU of 8 saved banks.** Up to **8** saved `.bin` banks per model
  are retained. Passing `--slot-save-dir` pointing at `llama-server`'s
  `--slot-save-path` deletes evicted `.bin` files on disk automatically.
- **Full selection parity.** Supports `--store user|kb|all` (default `all`),
  `--limit-tokens` (**64** to **8192**), `X-Aimee-Persona` and `X-Aimee-Role`
  headers, front-loaded `instructions`, compacted tool-loop hint fallback, and
  `session_start` baseline recall.

## 1. Start `llama-server` with slot persistence

Enable `--slot-save-path` so `llama-server` can save and restore KV and
recurrent state snapshots:

```sh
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

This works with any GGUF checkpoint for `gemma4-e2b`, `gemma4-e4b`,
`gemma4-12b`, `gemma4-26b`, `qwen3-8-27b`, or `qwen4-35b-a3b`.

## 2. Start `serve-llamacpp`

Using the standalone `aimee-native` binary:

```sh
aimee-native --root /var/lib/aimee-native serve-llamacpp \
  --listen 127.0.0.1:8001 \
  --llamacpp-url http://127.0.0.1:8080 \
  --model gemma4-12b \
  --slot-id 0 \
  --slot-save-dir /var/lib/aimee-native/slots \
  --store all
```

Or through a dedicated model plugin CLI:

```sh
aimee-gemma4-12b connect-aimee --aimee-home /absolute/path/to/enrolled-profile

aimee-gemma4-12b serve-llamacpp \
  --listen 127.0.0.1:8001 \
  --llamacpp-url http://127.0.0.1:8080 \
  --slot-id 0 \
  --slot-save-dir /var/lib/aimee-native/slots \
  --store all \
  --limit-tokens 6144
```

Point any OpenAI-compatible client at `http://127.0.0.1:8001/v1` without
putting memory text in `messages`.

## Stock `llama-server` behavior

- **Prefix matching on loopback.** Stock `llama-server` matches cached KV slots
  by longest common token prefix (`cache_prompt: true`). After restoring a
  slot, `serve-llamacpp` prepends the canonical bank prefix on the internal
  loopback request to `llama-server`. Clients never send or receive memory
  text, and `llama-server` skips prefilling the restored tokens, though
  `usage.prompt_tokens` counts the cached bank tokens.
- **Hybrid Attention + Gated DeltaNet models.** For `qwen3-8-27b` and
  `qwen4-35b-a3b`, `llama.cpp` serializes both KV cache and recurrent state
  into the saved `.bin` slot file.
