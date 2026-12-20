# Architecture and three-slot native memory

Putting memory in the chat prompt creates two problems. First, the model must
re-read that text on every turn and cannot separate trusted state from
untrusted conversation messages. Second, prepending dynamic recall at token 0
mutates the prefix whenever recalled facts change, which invalidates the
inference engine's KV and recurrent state cache for the entire conversation.

Aimee Native splits those concerns. Aimee owns authentication, enrollment,
source selection, and policy. The local inference host prepares an immutable
static prefix for persona instructions and CLI tool definitions, attaches
turn-specific memory only at the tail of the current request, and runs the
model with locally supplied weights.

## System and trust boundary

Two deployment paths share one Aimee enrollment and one protocol family, while
using different runtime mechanisms on the inference host:

```mermaid
flowchart TB
  Client["Client or Agent Harness (OpenAI API)"]

  subgraph Host["Local Inference Host"]
    subgraph PathA["Path A: Multi-engine HTTP bridge (aimee-native)"]
      Bridge["http_bridge.rs (routing, Slot 0+1 cache, hybrid loop)"]
      Rad["RadianceEngine (serve-radiance)"]
      Llama["LlamaCppEngine (serve-llamacpp)"]
      Prefix["PrefixCacheEngine (SGLang, MLX, Strata, Basalt)"]
      Bridge --> Rad
      Bridge --> Llama
      Bridge --> Prefix
    end

    subgraph PathB["Path B: Dedicated vLLM model plugin"]
      Broker["model_broker.rs (selection.sock)"]
      Vllm["Unmodified vLLM 0.30.0 (AimeeWorker + control.sock)"]
      Broker <-->|"withdraw, prepare, refresh"| Vllm
    end

    Engines["Local Inference Server (Radiance, llama-server, SGLang, MLX, Strata, Basalt)"]
    Rad -->|"POST /v1/native/banks + native_bank_id"| Engines
    Llama -->|"POST /slots/id?action=save or restore"| Engines
    Prefix -->|"Immutable leading prefix warm + forward"| Engines
  end

  subgraph Aimee["Aimee Server (mTLS over HTTPS)"]
    Prim["POST /v1/native/primitive"]
    Tools["POST /v1/native/tools"]
    Cmds["POST /v1/commands/group.verb"]
    Store["POST /v1/memory/store"]
  end

  Client -->|"No memory in messages"| Bridge
  Client -->|"Bearer VLLM_API_KEY"| Vllm
  Bridge -->|"mTLS (remote.conf + client.crt/key)"| Prim
  Bridge -->|"Optional (--native-tools)"| Tools
  Bridge -->|"In-runtime [R] calls"| Cmds
  Bridge -->|"In-runtime [W] calls"| Store
  Broker -->|"mTLS (verified recipient pin)"| Prim
```

The trust boundary sits at the mTLS edge between the inference host and Aimee:

- **Aimee owns authority.** Enrollment, token issuance, revocation, store
  scoping (`user`, `kb`, `all`), and record selection live on the Aimee server.
  The launcher stores only the thin-client profile path (`remote.conf`,
  `tls/client.crt`, `tls/client.key`, and `remote-ca.pem` when pinned), never a
  copied bearer token or private key.
- **The inference host owns weights and state.** Model checkpoints, tokenizers,
  prepared KV tensors, Gated DeltaNet checkpoints, and warm bank caches stay
  local. Aimee never loads weights or sees internal model state.
- **Delivered bytes remain visible locally.** Once Aimee releases a record to
  the host, local code cannot hide it from a compromised host. Revoking the
  client blocks future requests without retracting bytes already delivered.

## Three-slot native layout: static prefix and ephemeral tail

Every HTTP-bridged engine (`serve-radiance`, `serve-llamacpp`, `serve-sglang`,
`serve-mlx`, `serve-strata`, and `serve-basalt`) separates long-lived native
context from turn-specific recall across three slots:

| Slot | Content | Source | Lifetime | Placement on HTTP bridges |
|---|---|---|---|---|
| **Slot 0** | Persona and role `instructions` | `POST /v1/native/primitive` | Static across a session | Front of static bank (token 0) |
| **Slot 1** | Model-rendered Native CLI Tool Bank | `POST /v1/native/tools` | Static per tool-bank digest | Immediately after Slot 0 in static bank |
| **Slot 2** | Recalled `records` plus resolved `prefetch_context` | `POST /v1/native/primitive` + gated local index prefetch | Ephemeral per turn | Appended to the current request tail as `<aimee-memory>...</aimee-memory>` |

```mermaid
flowchart LR
  subgraph Immutable["Immutable Cached Prefix (Reused Across Turns)"]
    S0["Slot 0: Persona and Role Instructions"]
    S1["Slot 1: Native CLI Tool Bank (model dialect)"]
    H["Conversation History (Turns 1 .. N-1)"]
    U["Current Turn N (user or tool message)"]
    S0 --> S1 --> H --> U
  end

  subgraph Ephemeral["Ephemeral Tail (Current Request Only)"]
    S2["Slot 2: aimee-memory block (recalled records + prefetch)"]
  end

  U --> S2
  S2 -.->|"Dropped before Turn N+1"| Next["Next Turn N+1 reuses full Immutable prefix"]
```

This split exists to protect prefix-cache hit rates. On a multi-turn coding
session, the recalled records in Slot 2 shift as the user moves between files.
If Slot 2 lived inside the leading bank, every memory change would change
`native_bank_id` and force the inference engine to re-prefill the entire
conversation history.

Instead, `compute_static_bank_identity` hashes only `static-v1`, the model ID,
Slot 0 `instructions`, and Slot 1 `tool_bank_digest` (or rendered text) into
`aimee-static-<20-hex>`. On Radiance, that static bank warms once via
`POST /v1/native/banks` and attaches as `native_bank_id`. On `llama.cpp`, it
saves to a deterministic slot snapshot (`aimee-<24-hex>.bin`). On SGLang, MLX,
Strata, and Basalt, it sits at the front of `messages` for automatic prefix
caching.

`attach_ephemeral_slot2_tail` appends Slot 2 inside an
`<aimee-memory>...</aimee-memory>` block to the last `user` or `tool` message
on the current in-flight request only (or pushes a new `user` message if the
last message has another role). Because the client never stores that injected
tail in its own history, Turn `N+1` arrives with the unchanged
`[Slot 0+1 + Turns 1..N]` prefix intact.

When `--native-tools` is enabled, `check_combined_native_budget` enforces a
combined ceiling across all three slots (**16,384** tokens by default, minimum
**512**, configurable via `--native-budget-tokens` or
`X-Aimee-Native-Budget`). That budget is separate from the model's conversation
context window. Exceeding it fails closed with HTTP **400**.

## Multi-engine HTTP bridge request lifecycle

All six HTTP-bridged engines share one request handler in
`distribution/launcher/src/engine/http_bridge.rs`. Each engine implements only
`BridgeBackend::prepare_and_attach` and optional extra `GET` passthrough routes.

```mermaid
sequenceDiagram
  participant C as Client
  participant B as http_bridge.rs
  participant SC as StaticBankFallbackCache
  participant A as Aimee Server (mTLS)
  participant E as Upstream Engine

  C->>B: POST /v1/chat/completions
  B->>B: Strip x-anthropic-billing-header from system/developer messages
  B->>B: Check is_short_utility_request (no tools, reasoning_effort=none, max_tokens 1..=512)

  alt Short utility classifier call
    B->>E: Forward unchanged (no persona, memory, or tools)
    E-->>C: Raw response or SSE stream
  else Standard turn
    B->>B: Extract task_hint (<=1024 B) + project/cwd (headers or message markers)
    B->>A: POST /v1/native/primitive (query, fallback to session_start if 0 records)
    alt Aimee returns primitive
      A-->>B: instructions + records + prefetch_hints
      B->>SC: Remember Slot 0 by (persona, role)
    else Aimee unreachable or denied
      B->>SC: Lookup cached Slot 0 (omit Slot 2 recall)
    end

    opt Native tools enabled (--native-tools or X-Aimee-Native-Tools: true)
      B->>A: POST /v1/native/tools
      alt Aimee returns tool bank
        A-->>B: NativeToolsBank (commands, exemplars, loop_policy, grammar)
        B->>SC: Remember Slot 1 NativeToolsBank
      else Tools authority unavailable
        B->>SC: Fallback to cached Slot 1 bank (if any)
      end
      opt Project/workspace/cwd present and prefetch_hints non-empty
        B->>A: Resolve up to 2 hints (index structure / index find)
        A-->>B: Bounded prefetch context appended to Slot 2
      end
      B->>B: Render Slot 1 dialect, check 16k budget, inject aimee_cli + grammar
    end

    B->>E: Backend prepare_and_attach (warm/reuse Slot 0+1 bank, attach Slot 2 tail)
    alt Native tools active
      B->>E: Run bounded hybrid loop (up to max_hops, convert to SSE if stream=true)
      E-->>C: Final completion or passthrough tool calls
    else Standard memory bridge
      B->>E: Forward request verbatim
      E-->>C: Passthrough response or live SSE stream
    end
  end
```

### Prefix-cache stability controls

Four mechanisms inside `http_bridge.rs` prevent unrelated client behavior from
thrashing the upstream KV cache:

- **Volatile billing-header stripping.** `strip_volatile_system_headers`
  removes `x-anthropic-billing-header:` lines (such as Claude Code's
  per-request `cch=<hash>`) from `system` and `developer` messages before
  forwarding. Leaving a changing hash at token 0 resets prefix reuse to zero on
  every turn.
- **Short utility request bypass.** `is_short_utility_request` skips all
  persona, memory, and tool injection when a request has no `tools`, sets
  `reasoning_effort` to `"none"`, and caps `max_tokens` (or
  `max_completion_tokens`) at **1..=512**. This keeps background classifiers
  fast and unpolluted.
- **In-memory static fallback cache.** `StaticBankFallbackCache` retains the
  last fetched Slot 0 (keyed by `(persona, role)`) and Slot 1
  (`NativeToolsBank`). A brief Aimee outage drops Slot 2 recall rather than
  dropping `native_bank_id` and invalidating the live KV cache.
- **Prefix fingerprint diagnostics.** Set `AIMEE_NATIVE_DEBUG_PREFIX=1` in the
  bridge environment to log `native_bank_id`, tool-array hash, and short hashes
  of the first four messages on stderr for cache-miss debugging.

## vLLM plugin selection and preparation lifecycle

The dedicated vLLM plugins (`aimee-gemma4-*`, `aimee-qwen*`) do not use an HTTP
proxy. Instead, `VllmEngine` supervises an unmodified vLLM **0.30.0** process
with `AimeeWorker` and `NativeAdmission` middleware, paired with the Rust
selection broker (`distribution/launcher/src/model_broker.rs`) over two private
`0600` Unix sockets (`selection.sock` and `control.sock`).

```mermaid
sequenceDiagram
  participant C as Client
  participant M as vLLM NativeAdmission
  participant B as model_broker.rs (selection.sock)
  participant A as Aimee Server (mTLS)
  participant W as AimeeWorker (control.sock)

  Note over M,W: Startup begins paused (GET /health returns 503)
  C->>M: POST /v1/chat/completions (Bearer VLLM_API_KEY)
  M->>B: Select (query, persona, role)
  B->>A: POST /v1/native/primitive (pinned recipient identity)

  alt Aimee denies, unreachable, or enrollment changed
    B-->>M: Error (authorized native selection unavailable)
    M-->>C: HTTP 503 (strict fail closed)
  else Warm view matches active catalog
    B->>A: Recheck POST /v1/native/primitive
    A-->>B: Matching source confirmed
    B-->>M: Active publication + catalog_digest
    M->>W: Execute with pinned native attention / GDN bank
    W-->>C: Completion (GET /health now 200)
  else Cold or changed working set
    B->>W: control op=withdraw (returns generation)
    B->>W: control op=prepare (facts[0]=instructions, up to 32 items)
    W-->>B: Receipt committed in prepared-model/
    B->>A: Recheck POST /v1/native/primitive before activation
    B->>W: Atomic catalog.json update + control op=refresh
    B->>A: Recheck POST /v1/native/primitive after activation
    B-->>M: Active publication + catalog_digest
    M->>W: Execute with newly activated native bank
    W-->>C: Completion
  end
```

In vLLM plugins, `build_prepared_facts` places trimmed `instructions` first
followed by authorized records, capped at **32** items. Attention-only adapters
(Gemma4 and Muse Glimmer 1.5) encode memory at ordinary positions and shift
live conversation positions after the memory prefix. Hybrid adapters (Qwen 3.8,
Qwen4, and NemoChonk Nano) capture attention KV, convolution history, and FP32
recurrent state together, bound to a `model_revision` and
`native_system_context`.

## Authority failure behavior by deployment path

The two paths make a deliberate tradeoff on Aimee reachability. Know which one
you are running before relying on an outage rule:

| Condition | vLLM plugin (`serve`) | Multi-engine HTTP bridge (`serve-*`) |
|---|---|---|
| **Aimee unreachable or denies `/v1/native/primitive`** | **Fail closed (HTTP 503).** Refuses the request; never serves a stale bank. | **Degrades without Slot 2 recall.** Reuses cached static Slot 0+1 if warm (preserving KV cache), or forwards with no memory bank attached. Never injects unverified Slot 2 memory. |
| **Aimee unreachable or denies `/v1/native/tools`** | Not applicable (vLLM plugins do not run the HTTP bridge tool loop). | **Degrades gracefully.** Uses cached Slot 1 bank if previously fetched; otherwise serves without native CLI tools. |
| **Upstream engine fails bank prepare or restore** | Fails selection and withdraws admission (**HTTP 503**). | Fails closed with **HTTP 502**. |
| **Combined Slot 0 + 1 + 2 exceeds native budget** | Enforced by `max_memory_tokens` (**64..=8192**) and memory/disk admission caps. | Fails closed with **HTTP 400**. |
| **Client enrollment changes on disk** | Verified on every turn via `expected_recipient`; refuses until reconnected and restarted. | `thin_client::open` verifies endpoint match and file modes (`0600`, no symlinks) on every call. |
| **Empty authorized working set** | Serves ordinary text-only inference with no bank attached. | Serves ordinary text-only inference without evicting warm banks belonging to other sessions. |

## Bank identity and per-model LRU eviction

Every HTTP-bridged engine isolates warm bank tracking by model ID using the
shared `ModelBankLru` (`distribution/launcher/src/engine/mod.rs`), retaining up
to **8** warm banks per model:

- **Static bank identity (`compute_static_bank_identity`):** Used by Radiance
  (`serve-radiance`). Hashes `static-v1`, model ID, trimmed Slot 0
  `instructions`, and Slot 1 `tool_bank_digest` into `aimee-static-<20-hex>`.
  Before warm reuse, Radiance checks `GET /v1/native/banks?model=...` so an
  upstream restart or manual eviction triggers a clean re-warm. Evicted banks
  are deleted via `POST /v1/native/banks/delete`.
- **Combined bank identity (`compute_bank_identity`):** Hashes model ID,
  optional instructions, optional tool bank digest, and sorted
  `(owner_id, record_id, record_revision)` tuples into `aimee-<24-hex>`.
  `serve-llamacpp` and `PrefixCacheEngine` pass a static-only `Primitive`
  (Slot 0 + Slot 1, empty `records`) into `compute_bank_identity` so saved
  `.bin` files and warmed prefixes remain cache-stable while Slot 2 attaches at
  the tail. On `llama.cpp`, evicted `.bin` snapshots are unlinked from
  `--slot-save-dir` when that flag is set.

## Related guides

- **Native CLI tool loop and five model dialects:**
  [Native CLI tools](native-tools.md)
- **Wire schemas for all four Aimee endpoints:**
  [Aimee compatibility](aimee-compatibility.md)
- **Engine comparison and startup flags:** [Supported engines](engines.md)
- **Source layout and extending engines:** [Development](development.md)
