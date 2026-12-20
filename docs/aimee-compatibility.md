# Aimee release and protocol compatibility

The pinned baseline application release is
[Aimee v1.0.2](https://github.com/RakuenSoftware/aimee/releases/tag/v1.0.2)
(commit `204d4e55828993a7683cb2610fb4165e44cabb9f`, verified latest on
2026-11-03). The machine-readable pin lives in
[dependencies/aimee-release.json](../dependencies/aimee-release.json).

Aimee, Aimee Native, vLLM, Radiance, `llama.cpp`, SGLang, MLX, Strata, Basalt,
Torch, and model checkpoints version independently. Live application validation
against v1.0.2 is recorded in
[the .252 validation report](validation/aimee-v1.0.2-20261103.md) (**27**
checks) and [the .253 RTX 5080 report](validation/aimee-5080-20261103.md).

Aimee **0.4.6** lacks `POST /v1/native/primitive` and cannot serve enrolled
native-memory clients. Optional `--native-tools` features additionally require
an Aimee server exposing `POST /v1/native/tools`,
`POST /v1/commands/<group>.<verb>`, and `POST /v1/memory/store`.

## Enrolled mTLS endpoints

All seven serving backends authenticate with an existing enrolled Aimee
thin-client profile (`remote.conf`, `tls/client.crt`, `tls/client.key`, and
`remote-ca.pem` when pinned). `connect-aimee` verifies file ownership and
owner-only permissions (`0600`, no symlinks), establishes mTLS, and validates
the endpoint. It stores only the profile path; every subsequent turn reopens
the live profile. A refreshed bearer token under the same identity is picked up
automatically. A changed endpoint or client identity requires reconnecting and
restarting the service.

```mermaid
flowchart LR
  Host["Inference Host (aimee-native or vLLM plugin)"]
  Host -->|"1. Every turn: POST /v1/native/primitive"| P["Memory and Instructions (Slots 0 + 2)"]
  Host -->|"2. Optional (--native-tools): POST /v1/native/tools"| T["CLI Tool Catalog and Grammar (Slot 1)"]
  Host -->|"3. In-runtime [R] + prefetch: POST /v1/commands/group.verb"| C["Read-Only Command Execution"]
  Host -->|"4. In-runtime [W]: POST /v1/memory/store"| S["Authorized Memory Write"]
```

All four endpoints enforce HTTPS with enrolled mTLS identity, refuse HTTP
redirects, enforce `remote-ca.pem` pin semantics when present, and cap HTTP
responses at **1 MiB**.

## `POST /v1/native/primitive`

Returns prioritized persona/role instructions (Slot 0), authorized source
records (Slot 2), and optional deterministic prefetch hints.

### Request payload

```json
{
  "task_hint": "the current user question",
  "limit_tokens": 6144,
  "store": "all",
  "persona": "engineer",
  "role": "reviewer",
  "project": "aimee-native",
  "workspace": "main",
  "cwd": "/home/user/dev/aimee-native"
}
```

- **`task_hint` or `session_start`:** Standard requests send a nonblank
  `task_hint` of at most **16,384** bytes (the multi-engine HTTP bridges cap
  extracted message hints at **1,024** UTF-8 bytes, falling back from `user` to
  `assistant`, `tool`, `system`, or `prompt`). When a lexical query returns
  zero records, the bridge sends `{"session_start": true, ...}` to fetch the
  session baseline.
- **`limit_tokens`:** Integer in **64..=8192**. Multi-engine bridges default to
  **6,144** so persona/role instructions and recalled records fit together;
  vLLM plugins default to **1,024**.
- **`store`:** One of `user`, `kb`, or `all`. Current source defaults to `all`
  (personal plus attached shared KB, degrading to personal-only if no KB is
  attached); signed `v0.3.4` wheels request `user`.
- **`persona` and `role` (optional):** Forwarded from `X-Aimee-Persona` and
  `X-Aimee-Role` headers.
- **`project`, `workspace`, and `cwd` (optional):** Forwarded from
  `X-Aimee-Project`, `X-Aimee-Workspace`, and `X-Aimee-Cwd` headers. On HTTP
  bridges, missing `project` and `cwd` values are also inferred from standard
  working-directory lines in request messages (stripping bullets, quotes, and
  `/.aimee/worktrees/...` suffixes).

### Response payload (dual record wire format)

`primitive.rs` accepts two wire shapes inside `records`: legacy L3 rows and
native typed-fact rows. Both normalize into the same `(owner_id, record_id,
record_revision)` identity checked by `Primitive::validate`.

```json
{
  "schema": 1,
  "instructions": "Optional prioritized persona and role instructions.",
  "prefetch_hints": [
    { "kind": "path", "value": "src/engine/http_bridge.rs" },
    { "kind": "symbol", "value": "run_hybrid_cli_loop" }
  ],
  "records": [
    {
      "id": 7,
      "content": "Legacy L3 approved fact.",
      "version": {
        "schema_version": 1,
        "owner_id": "00000000-0000-0000-0000-000000000001",
        "record_id": "7",
        "record_revision": "3"
      }
    },
    {
      "native_source": {
        "entity": "00000000-0000-0000-0000-000000000002",
        "field": "memory/fact",
        "selector": "codename",
        "version": {
          "commit": "00000000-0000-0000-0000-0000000000aa",
          "operation": 1,
          "belief": 42
        }
      },
      "text": "Native typed fact bound to entity and belief commit."
    }
  ]
}
```

Native typed-fact rows map `entity` to `owner_id`, `<field>:<selector>` (or
`<field>` when `selector` is empty) to `record_id`, and
`<commit>/<operation>@<belief>` to `record_revision`.

### Validation and failure rules

- **Bounds and uniqueness:** `schema` must equal **1**, `records` holds at most
  **32** unique `(owner_id, record_id)` entries, `owner_id` must be a
  36-character lowercase UUID, each record body is non-empty and at most
  **1 MiB**, and legacy rows with `id > 0` must match `version.record_id` and
  carry an ASCII-digit `record_revision`.
- **vLLM plugins fail closed (HTTP 503):** Empty selection produces ordinary
  text-only inference. A malformed payload, HTTP denial, changed enrollment, or
  unreachable Aimee server refuses the request rather than reusing a stale
  bank.
- **Multi-engine HTTP bridges degrade without Slot 2 recall:** When
  `/v1/native/primitive` is unreachable or returns an error, `http_bridge.rs`
  omits Slot 2 recall instead of blocking local inference. If static Slot 0+1
  was cached earlier in the process, it reuses that static bank to keep the
  upstream KV cache warm; otherwise it forwards without any bank attached.
  Unverified Slot 2 memory is never injected.
- **Model-host visibility:** Once Aimee delivers a record to the inference
  host, that host can inspect it; revoking the client stops future requests but
  cannot retract bytes already delivered.

## `POST /v1/native/tools` (optional `--native-tools`)

Fetches the authorized CLI tool catalog, loop policy, exemplars, and optional
EBNF grammar for Slot 1.

### Request payload

```json
{
  "profile": "agent",
  "native_budget_tokens": 16384,
  "include_passthrough": true,
  "include_grammar": true,
  "include_exemplars": true
}
```

### Validation rules

`NativeToolsBank::validate` requires `schema == 1`, `surface == "cli"`, a
71-character `sha256:<64-hex>` `digest`, `token_estimate <= budget_tokens`, and
every command's `execution` class to be either `"runtime_read"` or
`"passthrough"`. Response size is capped at **1 MiB**.

## `POST /v1/commands/<group>.<verb>` and `POST /v1/memory/store`

Used only when `--native-tools` (or `X-Aimee-Native-Tools: true`) is active on
an HTTP-bridged engine. Aimee re-authorizes every call independently over mTLS.

- **In-runtime reads (`POST /v1/commands/<method>`):** Only commands marked
  `execution: "runtime_read"` in the current `NativeToolsBank` may be invoked.
  The bridge sends `{"for_model": true, "max_result_tokens": <n>, "args": [...],
  "query": <args[0]>, "project": ..., "workspace": ..., "cwd": ...}`.
- **In-runtime memory writes (`POST /v1/memory/store`):** Invoked when the
  model calls `memory store` (`method: "memory.store"`). The bridge sends
  `{"key": ..., "content": ..., "tier": "L2", "kind": "fact", "store": "user",
  "project": ..., "cwd": ...}` (adding `workspace` only when `store != "user"`,
  and optional `scope`).

See [Native CLI tools](native-tools.md) for the five model dialects, loop
guardrails, and `GET /v1/native/telemetry`.

## Legacy Go research dependency

The Go raw-row exporter, restricted module-bus ingress, and sparse-image
authorization fixtures target the historical Aimee commit pinned in
[dependencies/aimee-source.json](../dependencies/aimee-source.json). Aimee
v1.0.2 retired `modules/memory/readcontract`, `ExportMemoryRows`,
`ExportMemoryRowsSelected`, and the earlier restricted-search API.

Those Go tools are not part of enrolled serving and must not be deployed as a
v1.0.2 policy bridge. When you need them for research reproduction, extract the
pinned `server-go` tree into an ignored workspace with
`scripts/prepare-research-dependency.py` (see [Development](development.md)).
Do not switch a modern sibling `../aimee` checkout or copy retired core policy
code into this repository.
