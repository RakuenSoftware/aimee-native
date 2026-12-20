# Operate a vLLM model plugin

This guide covers configuring, running, and troubleshooting the dedicated vLLM
model plugins after you have enrolled the host and installed release **v0.3.4**
([Installation: Path B](install.md#path-b-install-the-signed-vllm-model-plugins-v034))
or built all **8** plugins from source
([Installation: Path C](install.md#path-c-build-all-8-vllm-model-plugins-from-source)).

One serving process binds one model plugin. All **8** packages share
`aimee-native-runtime`, while model weights, native-bank checkpoints,
precision, and position protocols must match exactly. Matching layer dimensions
do not make a different checkpoint compatible.

## Startup and authority lifecycle

Unlike the multi-engine HTTP bridges, vLLM plugins strictly fail closed on
Aimee outage, denial, or enrollment drift:

```mermaid
stateDiagram-v2
  [*] --> Paused: Process starts (GET /health = 503, control.sock = paused)
  Paused --> Selecting: First authenticated canary POST /v1/chat/completions
  Selecting --> Active: Warm receipt matches + Aimee recheck passes
  Selecting --> Preparing: Cold or changed working set
  Preparing --> Active: withdraw, prepare, recheck, catalog refresh, recheck
  Preparing --> Paused: Authority error or budget failure (HTTP 503, withdraw)
  Selecting --> Paused: Aimee unreachable, denied, or recipient changed (HTTP 503)
  Active --> Selecting: Every subsequent turn rechecks Aimee over mTLS
  Active --> [*]: Supervisor shutdown
```

See [Architecture: vLLM plugin selection and preparation lifecycle](architecture.md#vllm-plugin-selection-and-preparation-lifecycle)
for the socket-level sequence diagram.

## Write `serving.json`

Create a private `serving.json` for your model instance. Replace the model
directory, GGUF path, profile, and 64-character lowercase SHA-256 (computed
with `sha256sum /models/model.gguf`) with your local checkpoint values. The
managed launcher fills the recipient identity, adapter library, catalog, and
private socket bindings automatically.

```json
{
  "model": "/models/gemma4-12b",
  "gguf_weights": "/models/gemma4-12b/model.gguf",
  "gguf_weights_sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS",
  "gguf_weight_profile": "UD-Q4_K_XL",
  "gguf_matrix_backend": "triton",
  "host_memory_budget": 8589934592,
  "device_memory_budget": 536870912,
  "disk_budget": 17179869184,
  "native_system_context": "",
  "serve": {
    "host": "127.0.0.1",
    "port": 8000,
    "tensor_parallel_size": 1,
    "max_model_len": 2048,
    "max_num_seqs": 4,
    "max_num_batched_tokens": 256,
    "gpu_memory_utilization": 0.75,
    "enable_prefix_caching": false,
    "async_scheduling": false,
    "enable_model_compilation": false,
    "enable_piecewise_graphs": false,
    "v2_model_runner": false
  }
}
```

`model` must be a local directory holding the matching `config.json` and
tokenizer. Keep the original checkpoint intact; native preparation writes only
instance-owned state under `--root`.

### Model-specific requirements

- **Qwen 3.8 27B (`Q4_K_M`):** Set `enable_hybrid_native: true`, an immutable
  lowercase hexadecimal `model_revision` (at least **40** characters),
  `gguf_weight_profile: "Q4_K_M"`, and a text-only `qwen3_5_text` /
  `Qwen3_5ForCausalLM` configuration. Its tested checkpoint SHA-256 is
  `31629f53165ab6a7dad8c9847dcfd1fdf55829dac1e6e748f4a68581b0033d34`. Set
  `device_memory_budget` to at least **256 MiB** for the short recall fixture
  (128 MiB fails admission; larger working sets need more). Vision configs
  require a projector and are outside this text-only profile.
- **Gemma4 26B A4B (`Q3_K_M`):** Run without CPU offload. Enabling offload on
  CUDA hit an upstream uninitialized-parameter failure during load, and a
  selective UVA attempt requesting 8 GiB CPU offload with a ~10 GiB GPU
  reservation offloaded only 0.02 GiB, climbed to 12.15 GiB GPU use, and ran
  out of memory. The qualified profile reserves **13.69 GiB** of VRAM and needs
  that space free at startup.
- **Qwen4 35B A3B (`aimee-qwen4-35b-a3b`):** Hybrid Gated DeltaNet MoE plugin
  available in source builds (not in the `v0.3.4` wheel set). Requires
  `enable_hybrid_native: true`, an immutable `model_revision`, and local
  hardware qualification before production vLLM deployment.
- **Muse Glimmer 1.5 30B (`aimee-muse-glimmer-1-5-30b`):** Attention-only
  sliding + full NoPE plugin (**52** layers, `head_dim: 128`,
  `num_key_value_heads: 2`, `sliding_window: 2048`) available in source builds.
  Requires local hardware qualification before production vLLM deployment.
- **NemoChonk Nano 95B A7B (`aimee-nemochonk-nano-95b`):** Hybrid Gated Delta
  Product + sparse-attention MoE plugin (**72** sublayers: **8** attention,
  **32** GDP linear) available in source builds. Supports both Mistral native
  `params.json`/`tekken.json` checkpoints (passing `--config-format mistral`,
  `--load-format mistral`, and `--tokenizer-mode mistral` automatically when
  `config.json` is absent) and HuggingFace configs. Uses `[SYSTEM_PROMPT]` /
  `[/SYSTEM_PROMPT]` closed prefixes and requires `enable_hybrid_native: true`,
  an immutable `model_revision`, and local hardware qualification before
  production vLLM deployment.

### Memory budgets and vLLM limits

| Setting | Purpose |
|---|---|
| `host_memory_budget` | Native-bank host-memory admission cap (managed default **8 GiB**) |
| `device_memory_budget` | Native-bank GPU admission cap (managed default **512 MiB**) |
| `disk_budget` | Prepared-cache disk cap (default **16 GiB**; must fit the host reservation) |
| `memory_store` / `--store` | Aimee store scope (`user`, `kb`, or `all`; current source default `all`) |
| `max_memory_tokens` / `--limit-tokens` | Token budget requested from Aimee (**64** to **8192**; default **1,024**) |
| `native_system_context` | Startup system context captured with the native bank; Qwen hybrid requests must match it |
| `gpu_memory_utilization` | vLLM engine reservation target for weights and KV cache, separate from native-bank budgets and not a hard process-memory cap |

Leave `num_gpu_blocks_override` unset unless you have measured it on the exact
architecture and runtime. It counts runtime cache blocks, not tokens. In the
CUDA Qwen FP8 run, `512` hybrid blocks requested **24.5 GiB** on a 16 GiB GPU;
letting vLLM size blocks automatically avoided the failure. Do not copy block
overrides across architectures.

The enrolled path enforces single-GPU, eager synchronous V1 serving with prefix
caching, model compilation, speculative decoding, and multimodal input
disabled. Passing an unsupported flag fails startup rather than qualifying a
new mode.

## Start the service and send the first request

Set a nonempty `VLLM_API_KEY` in the process environment or a private service
environment file, then launch the model command:

```sh
export VLLM_API_KEY="replace-with-local-secret"
./venv/bin/aimee-gemma4-12b \
  --root /absolute/path/to/instance \
  serve --config ./serving.json
```

The service binds loopback (`127.0.0.1`). Send a normal authenticated
OpenAI-compatible chat request with no memory text, publication IDs, or Aimee
credentials in the payload:

```sh
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $VLLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"/models/gemma4-12b","messages":[{"role":"user","content":"What is my project codename?"}],"max_tokens":64}'
```

Use the model alias advertised by vLLM if you configured one.

### Runtime rules

- **Send a canary request before expecting `GET /health` 200.** Startup
  admission starts withdrawn, so `GET /health` returns **503** until the first
  authenticated request triggers authorized source selection and bank
  preparation. After activation succeeds, `/health` returns **200**. The
  private control socket reports `paused` once the model is loaded and ready
  for its first selection (see [the release validation harness](../scripts/validation/serving-release.py)).
- **Every turn checks Aimee authority.** A cold or changed working set pauses
  admission while the resident model prepares the new bank. A warm cache hit
  still rechecks Aimee before serving.
- **Failures close rather than serve stale state.** Empty selection falls back
  to ordinary text-only model behavior. An unavailable or denied Aimee response
  refuses the request (**HTTP 503**) instead of reusing an old bank.
- **Qwen hybrid requests must include `native_system_context`.** Supply the
  configured nonempty `native_system_context` as the first `system` message on
  every Qwen hybrid request; the runtime verifies it and strips that already
  captured turn before execution. Gemma's attention-only adapter accepts
  ordinary chat messages without that check.

## Operations and troubleshooting

Stop a foreground instance with its supervisor's normal termination signal. For
a managed system service, keep the unit file, instance root, and private
environment file owned by the operator. Never expose the private control or
selection Unix sockets over HTTP. Remove a retired instance's prepared cache
only after its process has exited.

For upgrades and rollback, see [Installation: Upgrades and rollback](install.md#upgrades-and-rollback).

| Symptom | What to check |
|---|---|
| `connect-aimee` fails | Profile path, owner-only `0600` modes (no symlinks), endpoint URL, `remote-ca.pem` pin, client revocation, and Aimee v1.0.2 reachability |
| HTTP **401** | The request is missing or mismatched on the instance's `VLLM_API_KEY` |
| HTTP **503** or selection unavailable | Aimee outage or denial, changed enrolled identity (reconnect and restart), or first canary preparation not yet completed |
| Bank or checkpoint mismatch | `config.json`/tokenizer directory, `gguf_weights_sha256`, `gguf_weight_profile`, runtime versions, or position protocol |
| Admission or budget failure | `host_memory_budget`, `device_memory_budget`, and `disk_budget` (separate from `gpu_memory_utilization`) |
| Unsupported vLLM version | Installed vLLM must match **0.30.0** (including qualified vendor suffixes) |
| FlashInfer sampler JIT error (`find_cuda_home`) in a container | Container lacks `nvcc`; set `VLLM_USE_FLASHINFER_SAMPLER=0` so vLLM uses the native PyTorch sampler |
| Go build fails on retired Aimee APIs | Enrolled serving needs no Go build; use the pinned research dependency in [Development](development.md) if building legacy Go tools |
