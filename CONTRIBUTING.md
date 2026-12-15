# Contributing to Aimee Native

Start with [README.md](README.md), [AGENTS.md](AGENTS.md), and
[Development](docs/development.md). Source contributions are licensed under
**AGPL-3.0-only**. Preserve third-party notices and dataset provenance in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[DATASETS.md](DATASETS.md).

## Ownership boundary

- **Keep authoritative storage and policy in Aimee.** This repository owns
  model adapters, local native-bank preparation, multi-engine serving
  integration, and tests. Do not copy core Aimee policy implementations here.
- **Never commit secrets, private memory, or weights.** Keep enrolled client
  keys, bearer tokens, private signing keys, production memory, and model
  weights out of git history and pull requests.
- **Preserve archived evidence.** Do not rewrite archived validation reports,
  benchmark bytes, signed release payloads, or historical runtime paths and
  hashes. Document corrections in a new report.

## Testing expectations

Run the CPU checks in [Development](docs/development.md#cpu-tests-no-model-weights-or-aimee-checkout)
before opening a pull request. If your change affects GPU serving or an
inference engine bridge, state the exact hardware, engine version, and
checkpoint you tested, and mark any skipped suites explicitly. Earlier GPU
results do not qualify changed binaries, and research fixture approvals do not
establish production authorization.
