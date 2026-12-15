# Aimee release and protocol compatibility

The pinned application target is
[Aimee v1.0.2](https://github.com/RakuenSoftware/aimee/releases/tag/v1.0.2)
(commit `204d4e55828993a7683cb2610fb4165e44cabb9f`, verified latest on
2026-11-03). The machine-readable pin lives in
[dependencies/aimee-release.json](../dependencies/aimee-release.json).

Aimee, Aimee Native, vLLM, Radiance, `llama.cpp`, SGLang, MLX, Strata, Basalt,
Torch, and model checkpoints version independently. Live application validation
against v1.0.2 is recorded in
[the .252 validation report](validation/aimee-v1.0.2-20261103.md) (27 checks)
and [the .253 RTX 5080 report](validation/aimee-5080-20261103.md).

Aimee **0.4.6** lacks `POST /v1/native/primitive` and cannot serve enrolled
native-memory clients.

## The `/v1/native/primitive` contract

All seven serving backends read an existing enrolled Aimee thin-client profile
(`remote.conf`, `tls/client.crt`, `tls/client.key`, and `remote-ca.pem` when
pinned). `connect-aimee` verifies file ownership and owner-only permissions
(`0600`), establishes mTLS, and checks the endpoint. It stores only the profile
path; every subsequent turn reopens the live profile. A refreshed token under
the same identity is picked up automatically. A changed endpoint or client
identity requires reconnecting and restarting the service.

### Request payload

```json
{
  "task_hint": "the current user question",
  "limit_tokens": 6144,
  "store": "all"
}
```

- **`task_hint` or `session_start`:** Standard requests send a nonblank
  `task_hint` of at most **16,384** bytes (the multi-engine HTTP bridges cap
  extracted message hints at **1,024** UTF-8 bytes). When a lexical hint
  returns zero records, the bridge sends `{"session_start": true, ...}` to
  fetch the session baseline.
- **`limit_tokens`:** Must be between **64** and **8,192**. Multi-engine
  bridges default to **6,144** so persona/role instructions and recalled
  records fit together; signed `v0.3.4` vLLM wheels default to **1,024**.
- **`store`:** One of `user`, `kb`, or `all`. Current source defaults to `all`
  (personal plus attached shared KB, degrading to personal-only if no KB is
  attached); signed `v0.3.4` wheels request `user`.
- **`persona` and `role` (optional):** Incoming `X-Aimee-Persona` and
  `X-Aimee-Role` HTTP headers are forwarded into these JSON fields.

### Response payload

```json
{
  "schema": 1,
  "instructions": "Optional prioritized persona and role instructions.",
  "records": [
    {
      "id": 7,
      "content": "An approved synthetic fact.",
      "version": {
        "schema_version": 1,
        "owner_id": "00000000-0000-0000-0000-000000000001",
        "record_id": "7",
        "record_revision": "3"
      }
    }
  ]
}
```

### Enforcement rules

- **Bounds and uniqueness:** `schema` must equal **1**, `records` holds at most
  **32** unique `(owner_id, record_id)` entries, each `version.record_id` must
  match `id`, and the full HTTP response is capped at **1 MiB**.
- **Transport:** HTTPS with enrolled mTLS identity is required. HTTP redirects
  are refused. `remote-ca.pem` is enforced with the standard thin-client pin
  semantics.
- **Fail closed:** Empty selection is valid and produces ordinary text-only
  inference. A malformed payload, HTTP denial, or unreachable Aimee server
  refuses the request rather than reusing a stale bank.
- **Model-host visibility:** Once Aimee delivers a record to the inference
  host, that host can inspect it; revoking the client stops future requests but
  cannot retract bytes already delivered.

## Legacy Go research dependency

The Go raw-row exporter, restricted module-bus ingress, and sparse-image
authorization fixtures target the historical Aimee commit pinned in
[dependencies/aimee-source.json](../dependencies/aimee-source.json). Aimee
v1.0.2 retired `modules/memory/readcontract`, `ExportMemoryRows`,
`ExportMemoryRowsSelected`, and the earlier restricted-search API.

Those Go tools are not part of enrolled serving and must not be deployed as a
v1.0.2 policy bridge. When you need them for research reproduction, extract
the pinned `server-go` tree into an ignored workspace with
`scripts/prepare-research-dependency.py` (see [Development](development.md)).
Do not switch a modern sibling `../aimee` checkout or copy retired core policy
code into this repository.
