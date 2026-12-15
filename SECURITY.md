# Security

Report suspected vulnerabilities privately through
[GitHub private vulnerability reporting](https://github.com/RakuenSoftware/aimee-native/security/advisories/new).
If that channel is unavailable, contact a repository maintainer directly. Never
post credentials, enrolled client keys, bearer tokens, private memory, or a
confidential exploit in a public issue.

## Scope and trust boundary

Fixes target the latest released version. Release candidates and research
fixtures carry only the validation scope recorded with them.

Aimee owns authentication, authorization, and scoped source release. Aimee
Native consumes the released projection on the inference host and fails closed
on denial or outage. Once Aimee delivers data to a model host, local code
cannot hide it from a compromised host, and revoking a client stops future
requests without retracting bytes already delivered.

## What to include in a report

- **Affected version or commit** and the engine subcommand (`serve`,
  `serve-radiance`, `serve-llamacpp`, `serve-sglang`, `serve-mlx`,
  `serve-strata`, or `serve-basalt`).
- **Runtime and model profile** (OS, engine version, hardware if relevant).
- **Reproduction steps** with synthetic records and redacted diagnostics, plus
  expected versus observed behavior.

Model weights and production memory are unnecessary for most boundary reports.
