# `llama.cpp` native memory (`serve-llamacpp`)

`serve-llamacpp` connects all **8** supported models to unmodified
**`llama.cpp` (`llama-server`)** across CUDA, ROCm, Vulkan, Apple Silicon
Metal, and CPU using slot state persistence.

If you have not installed `aimee-native` and enrolled the host yet, start with
[Installation: Path A](install.md#path-a-install-the-multi-engine-launcher-aimee-native).

## How it works

```mermaid
flowchart LR
  C["Client / Open WebUI / Aimee"] -->|"POST /v1/chat/completions (no memory in messages)"| B["aimee-native serve-llamacpp (:8001)"]
  B -->|"1. mTLS POST /v1/native/primitive"| A["Aimee Server (:8743)"]
  A -->|"Slot 0 instructions + Slot 2 records"| B
  B -->|"2a. Cold Slot 0+1: warm slot + POST /slots/id?action=save"| L["llama-server (:8080)"]
  B -->|"2b. Warm Slot 0+1: POST /slots/id?action=restore (if switched)"| L
  B -->|"3. POST /v1/chat/completions (id_slot + cache_prompt: true + ephemeral Slot 2 tail)"| L
```

- **Static Slot 0+1 snapshot, ephemeral Slot 2 tail.** `serve-llamacpp` hashes
  the model ID and static Slot 0+1 content into a deterministic snapshot file
  `aimee-<24-hex>.bin`. Unchanged static banks stay resident in `slot_id` with
  zero extra RPCs; switching between saved banks restores the `.bin` KV and
  recurrent state without re-prefilling. Turn-specific Slot 2 memory attaches
  ephemerally at the request tail as `<aimee-memory>` so changing recalls never
  invalidate the saved slot prefix. See [Architecture](architecture.md).
- **Authority and graceful degradation.** Every turn checks
  `POST /v1/native/primitive` over mTLS using the enrolled thin-client profile.
  If Aimee is unreachable, `serve-llamacpp` omits Slot 2 recall and reuses any
  cached static Slot 0+1 bank rather than blocking local inference or injecting
  unverified memory. If `llama-server` fails slot warm, save, or restore, the
  bridge returns HTTP **502**.
- **Per-model LRU of 8 saved banks.** Up to **8** saved `.bin` banks per model
  are retained. Passing `--slot-save-dir` (an absolute path matching
  `llama-server`'s `--slot-save-path`) deletes evicted `.bin` files on disk
  automatically.
- **Full selection parity and proxied routes.** Supports `--store user|kb|all`
  (default `all`), `--limit-tokens` (**64..=8192**, default **6,144**),
  `X-Aimee-*` context headers, automatic project/cwd inference, volatile
  billing-header stripping, short-utility classifier bypass, and
  `session_start` baseline recall. Proxies `GET /slots`, `GET /v1/models`,
  `GET /health`, and `GET /v1/health`, and serves `GET /v1/native/telemetry`.

## 1. Start `llama-server` with slot persistence

Enable `--slots` and `--slot-save-path` so `llama-server` can save and restore
KV and recurrent state snapshots:

```sh
mkdir -p -m 0700 /var/lib/aimee-native/slots

llama-server \
  -m /models/gemma4-12b-UD-Q4_K_XL.gguf \
  --alias gemma4-12b \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 32768 \
  --parallel 2 \
  --slots \
  --slot-save-path /var/lib/aimee-native/slots
```

This works with any GGUF checkpoint for `gemma4-e2b`, `gemma4-e4b`,
`gemma4-12b`, `gemma4-26b`, `qwen3-8-27b`, `qwen4-35b-a3b`,
`muse-glimmer-1.5-30b`, or `nemochonk-nano-95b` (`nemochonk-nano-95b` requires
`llama.cpp b13546` or newer).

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

### CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--listen` | `127.0.0.1:8001` | Local OpenAI-compatible HTTP ingress address |
| `--llamacpp-url` | `http://127.0.0.1:8080` | Upstream `llama-server` base URL |
| `--model` | none | Fallback model ID when omitted from a chat request body |
| `--slot-id` | `0` | Dedicated `llama-server` slot index used for save/restore |
| `--slot-save-dir` | none | Optional absolute path matching `--slot-save-path` for automatic LRU `.bin` deletion |
| `--limit-tokens` | `6144` | Token budget requested from `/v1/native/primitive` (**64..=8192**) |
| `--store` | `all` | Memory store scope: `all`, `user`, or `kb` |

To enable Slot 1 Native CLI tools on a `serve-llamacpp` turn, pass
`X-Aimee-Native-Tools: true` (and optional `X-Aimee-Native-Budget`) on the
request. See [Native CLI tools](native-tools.md).

## Stock `llama-server` behavior

- **Prefix matching on loopback.** Stock `llama-server` matches cached KV slots
  by longest common token prefix (`cache_prompt: true`). After restoring a
  slot, `serve-llamacpp` prepends the canonical static bank prefix on the
  internal loopback request to `llama-server` (merging into an existing leading
  `system` message when present). Clients never send or receive memory text,
  and `llama-server` skips prefilling the restored tokens, though
  `usage.prompt_tokens` counts the cached bank tokens.
- **Hybrid linear-state models.** For `qwen3-8-27b`, `qwen4-35b-a3b`, and
  `nemochonk-nano-95b`, `llama.cpp` serializes both KV cache and recurrent
  state into the saved `.bin` slot file.
