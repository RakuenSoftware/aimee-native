# Security

Report suspected vulnerabilities privately through
[GitHub private vulnerability reporting](https://github.com/RakuenSoftware/aimee-native/security/advisories/new).
If that channel is unavailable, contact a repository maintainer directly. Never
post credentials, enrolled client keys, bearer tokens, private memory, or a
confidential exploit in a public issue.

## Scope and trust boundary

Fixes target the latest released version. Release candidates and research
fixtures carry only the validation scope recorded with them.

Aimee owns authentication, authorization, and scoped source release. On the
inference host, authority failure behavior depends on the serving path:

- **Dedicated vLLM plugins (`serve`):** Strictly fail closed with HTTP **503**
  on Aimee denial, outage, or enrollment drift, and never serve a stale bank.
- **Multi-engine HTTP bridges (`serve-radiance`, `serve-llamacpp`,
  `serve-sglang`, `serve-mlx`, `serve-strata`, `serve-basalt`):** Degrade
  without Slot 2 memory recall when Aimee is unreachable (reusing cached static
  Slot 0+1 if warm to avoid busting the KV cache, or forwarding without memory
  attached) and never inject unverified Slot 2 records. When `--native-tools`
  is active, Aimee independently re-authorizes every
  `POST /v1/commands/<group>.<verb>` and `POST /v1/memory/store` call over
  mTLS; `passthrough` commands never execute in-runtime.

Once Aimee delivers data to a model host, local code cannot hide it from a
compromised host, and revoking a client stops future requests without
retracting bytes already delivered. See
[Architecture](docs/architecture.md#system-and-trust-boundary).

## What to include in a report

- **Affected version or commit** and the engine subcommand (`serve`,
  `serve-radiance`, `serve-llamacpp`, `serve-sglang`, `serve-mlx`,
  `serve-strata`, or `serve-basalt`).
- **Runtime and model profile** (OS, engine version, hardware if relevant).
- **Reproduction steps** with synthetic records and redacted diagnostics, plus
  expected versus observed behavior.

Model weights and production memory are unnecessary for most boundary reports.
