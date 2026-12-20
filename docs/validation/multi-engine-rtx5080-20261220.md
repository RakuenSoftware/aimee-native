# Multi-engine RTX 5080 validation report (2026-12-20)

This report records live serving and GPU kernel validation across all **8**
supported models and **7** inference engines on a single NVIDIA GeForce RTX
5080 (**16,303 MiB** VRAM, Blackwell `sm_120`, driver `620.70.10`, host **125
GiB** RAM) using disposable **96 GiB** RAM LXC guests on `.253`.

Each live test ran against an isolated loopback mTLS Aimee fixture server
(`validate_bridge_live.py` for the 6 HTTP-bridged engines; `validate_vllm_any.py`
for enrolled vLLM plugins). Fixture mTLS validation exercises the real wire
protocol, TLS pinning, cold-to-warm prefix reuse, revision updates, empty
working sets, and authority denial paths. It does not substitute for production
Aimee authorization qualification on a target deployment.

## Summary matrix

| Model | `llama.cpp` (`b13546`) | `vLLM 0.30.0` (Enrolled) | `SGLang 1.0.1` | `Basalt v0.10.0` | `Strata CUDA 13` | `Radiance 2.11.0` | `MLX` |
|---|---|---|---|---|---|---|---|
| `gemma4-e2b` | PASS **8/8** | PASS **9/9** (`264.6 ms` warm) | PASS **8/8** (`175.9 ms` warm) | No pack | Unsupported | Protocol **8/8** (+**8/8** `--native-tools`) | Protocol **8/8** |
| `gemma4-e4b` | PASS **8/8** | PASS **9/9** (`406.2 ms` warm) | PASS **8/8** (`1,685.7 ms` warm, `79/80` cached) | No pack | Unsupported | Protocol **8/8** | Protocol **8/8** |
| `gemma4-12b` | PASS **8/8** | PASS **9/9** (`732.9 ms` warm) | PASS **8/8** (`1,628.3 ms` warm, `83/84` cached) | PASS **8/8** (`472.5 ms` warm, `78/81` cached) | Unsupported | Protocol **8/8** | Protocol **8/8** |
| `gemma4-26b` | PASS **8/8** | PASS **9/9** (`Q3_K_M`, `494.1 ms` warm) | PASS **8/8** (`6,946.3 ms` warm, `83/84` cached) | PASS **8/8** (`282.3 ms` warm, `78/81` cached) | Unsupported | Protocol **8/8** | Protocol **8/8** |
| `qwen3-8-27b` | PASS **8/8** (`62 -> 112` cached) | PASS **9/9** (`UD-Q2_K_XL`, `57.7 s` warm, `3.3 ms` deny) | PASS **8/8** (`QUASAR-NVFP4`, `25.1 s` warm, `64` cached) | Single-GPU bound (`13.98 GiB` dense) | Unsupported | Protocol **8/8** | Protocol **8/8** |
| `qwen4-35b-a3b` | PASS **8/8** | Wheel GPU PASS; upstream V2-only PLE bound | PASS **8/8** (`Qwen4-35B-A3B-FP8`, `19.90 tok/s`, `6,180.9 ms` warm) | PASS **8/8** (`193.4 ms` warm, `86/90` cached) | PASS **8/8** (`Compact-v3`, `160.5 tok/s`, `86/90` cached) | Protocol **8/8** | Protocol **8/8** |
| `muse-glimmer-1.5-30b` | PASS **8/8** | Wheel GPU PASS; upstream FP4 embed mismatch | Upstream `muse_glimmer.py` omits CPU offload | Single-GPU bound (`14.6 GiB` dense) | Unsupported | Protocol **8/8** | Protocol **8/8** |
| `nemochonk-nano-95b` | PASS **8/8** (`32 -> 71` cached) | Wheel GPU PASS; unregistered in vLLM `0.30.0` | Unregistered in SGLang `1.0.1` | PASS **8/8** (`166.4 tok/s`, `59 GiB` RAM offload) | PASS **8/8** (`117.1 tok/s`, `87.9%` expert hit) | Protocol **8/8** | Protocol **8/8** |

## Live engine results

### `llama.cpp` (`serve-llamacpp`, `b13546` CUDA 13.5)

All **8/8** models passed all **8/8** bridge checks (**64/64** total): mTLS
enrollment, rev1 cold recall, rev1 warm recall with slot reuse, rev2 update,
SSE streaming, empty working set, graceful authority deny without Slot 2, and
`/v1/native/telemetry`.

- `qwen3-8-27b` confirmed prefix cache growth from **62** to **112** cached
  prompt tokens.
- `nemochonk-nano-95b` ran with MoE CPU offload into host RAM and confirmed
  prefix cache growth from **32** to **71** cached prompt tokens.

### SGLang `1.0.1` (`serve-sglang`)

**6/8** models passed all **8/8** live bridge checks (**48/48** total) using
`SGLANG_ENABLE_JIT_DEEPGEMM=0`, `--disable-decode-cuda-graph`, and
`--disable-prefill-cuda-graph`:

| Model | Checkpoint | Offload / backend flags | Cold / warm recall | RadixAttention cached tokens |
|---|---|---|---|---|
| `gemma4-e2b` | `google/gemma-4-E2B-it` (BF16) | `--attention-backend triton` | `175.9 ms` warm, `171.4 ms` SSE | Cached |
| `gemma4-e4b` | `google/gemma-4-E4B-it` (BF16) | `--attention-backend triton --cpu-offload-gb 5` | `31,797.9 ms` -> `1,685.7 ms` | `79/80` |
| `gemma4-12b` | `RedHatAI/gemma-4-12B-it-FP8-dynamic` | `--attention-backend triton --cpu-offload-gb 4` + text-only override | `12,149.9 ms` -> `1,628.3 ms` | `83/84` |
| `gemma4-26b` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` | `--attention-backend triton --cpu-offload-gb 18` | `20,648.9 ms` -> `6,946.3 ms` | `83/84` |
| `qwen3-8-27b` | `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` | `--attention-backend triton --fp4-gemm-backend marlin --cpu-offload-gb 12` | `136,438.9 ms` -> `25,105.3 ms` | `64` (hybrid Mamba + attention) |
| `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B-FP8` (`qwen4_exp` config) | `--enable-paged-experts --paged-experts-num-resident 32 --paged-experts-host-memory-gb 64 --moe-runner-backend triton --trust-remote-code` | `46,928.0 ms` -> `6,180.9 ms` (`19.90 tok/s` decode) | Paged MoE + pinned host PLE |

Two models hit upstream SGLang `1.0.1` limits:

- `muse-glimmer-1.5-30b`: `sglang/srt/models/muse_glimmer.py` builds its **52**
  decoder layers with a plain `nn.ModuleList` instead of
  `make_layers(..., maybe_offload_to_cpu)`. Passing `--cpu-offload-gb` does not
  offload layers during `construct_model`, exhausting **15.53 GiB** VRAM on the
  **17 GiB** NVFP4 checkpoint.
- `nemochonk-nano-95b`: `sglang/srt/models/` ships up to `mistral_large_4.py`
  and does not register `MistralLarge5` or `NemoChonk`.

### vLLM `0.30.0` (`aimee-<model> serve`)

All **8/8** source-built model plugin wheels passed the RTX 5080 GPU gate suite:

- `installed-models.py`: **105/105** passed.
- `bridge-gpu.py`: **117/117** passed (**0** skips).
- `portable_gpu.py`: **8/8** bit-exact on Blackwell `sm_120`.

**5/8** models passed all **9/9** live enrolled checks (**45/45** total: mTLS
enrollment, startup paused `/health=503`, unauthenticated `401`, rev1 cold
recall, active `/health=200`, rev1 warm recall, rev2 update, empty working set,
and fail-closed `503` on authority denial):

| Model | Checkpoint / quant | Cold recall | Warm recall | Fail-closed `503` |
|---|---|---|---|---|
| `gemma4-e2b` | BF16 | `8,262.5 ms` | `264.6 ms` | `5.3 ms` |
| `gemma4-e4b` | BF16 | `4,014.4 ms` | `406.2 ms` | `2.8 ms` |
| `gemma4-12b` | FP8 | `4,196.6 ms` | `732.9 ms` | `5.0 ms` |
| `gemma4-26b` | `Q3_K_M` GGUF (`gpu_memory_utilization=0.93`) | `12,491.6 ms` | `494.1 ms` | `4.8 ms` |
| `qwen3-8-27b` | `Qwen3.8-27B-UD-Q2_K_XL.gguf` (**9.3 GiB**, zero offload) | `81,725.9 ms` | `57,650.1 ms` | `3.3 ms` |

Three models hit upstream vLLM `0.30.0` limits:

- `qwen4-35b-a3b`: Official `Qwen/Qwen4-35B-A3B-FP8` declares
  `model_type: qwen4_moe`, while vLLM `0.30.0` registers
  `Qwen4ExpForConditionalGeneration` (`qwen4_exp` / `qwen4_exp_text`). With
  `qwen4_exp_text` accepted and `--cpu-offload-gb 50 --cpu-offload-params w13_weight,w2_weight`
  (`VLLM_USE_DEEP_GEMM=0`), the model loaded in **6.56 GiB** VRAM (**50.2 s**).
  However, vLLM `0.30.0`'s `Qwen4Exp` PLE layer prepares `ngram_context` only
  through V2 model runner `ModelState`, while `aimee_vllm` hybrid native
  serving requires V1 (`v2_model_runner=False`), raising
  `RuntimeError: PLE inputs were not prepared` during V1 `profile_run`.
- `muse-glimmer-1.5-30b`: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` quantizes
  `model.language_model.embed_tokens` as `W4A16_NVFP4` (packed width **3328**),
  while `vllm/model_executor/models/muse_glimmer.py` constructs
  `VocabParallelEmbedding` without `quant_config` (expecting BF16 width
  **6656**), failing with a tensor shape mismatch. `vllm-gguf-plugin` has no
  `muse_glimmer` loader.
- `nemochonk-nano-95b`: `MistralLarge5` / `NemoChonk` is not registered in
  vLLM `0.30.0` `ModelRegistry`.

### Basalt `v0.10.0` (`serve-basalt`, Blackwell `sm_120`)

All **4/4** single-card and MoE-offloadable Basalt packs passed all **8/8**
live checks (**32/32** total):

| Model | Pack | Warm recall | Cached tokens / speed |
|---|---|---|---|
| `gemma4-12b` | Gemma4 12B Basalt pack | `472.5 ms` | `78/81` cached |
| `gemma4-26b` | Gemma4 26B Basalt pack | `282.3 ms` | `78/81` cached |
| `qwen4-35b-a3b` | Qwen4 35B A3B STQ pack | `193.4 ms` | `86/90` cached |
| `nemochonk-nano-95b` | `Mistral-5-Nano-Preview-MXFP4.basalt` (**59 GiB** MoE RAM offload) | `682.3 ms` | `166.4 tok/s`, `74/75` cached, `82.0%` expert cache hit |

`qwen3-8-27b` (`13.98 GiB` dense weights) and `muse-glimmer-1.5-30b`
(`14.6 GiB` dense weights) are dense-only Basalt packs (`expertsInRam: false`).
Basalt does not CPU-offload dense layers, leaving too little free VRAM on a
single 16 GiB card for KV and state buffers even with `--spec 0 --max-context 1024`.
`gemma4-e2b` and `gemma4-e4b` have no Basalt packs.

### Strata CUDA 13 (`serve-strata`)

Both **2/2** Strata-supported models in the 8-model catalog passed all **8/8**
live checks (**16/16** total):

| Model | Pack / engine | Warm recall | Decode speed / cache |
|---|---|---|---|
| `qwen4-35b-a3b` | `Qwen4-35B-A3B-Compact-v3.strata` + `Qwen4-35B-A3B-PLE-Q4.gguf` (converted with `qwen4_strata_pack_fix.py --q4s` for main `strata`) | `1,053.7 ms` | `160.5 tok/s`, `99.9-100.0%` expert cache hit, `86/90` cached |
| `nemochonk-nano-95b` | `NemoChonk-Nano-95B-A7B-Compact.strata` (`strata-nemochonk 0.1.85`) | `1,517.6 ms` | `117.1 tok/s`, `87.9%` expert cache hit |

### Radiance `2.11.0` (`serve-radiance`) and MLX (`serve-mlx`)

- **Radiance `2.11.0`:** Passed **8/8** standard bridge protocol checks and
  **8/8** `--native-tools` checks (`turns_total=6`, `aimee_tools_calls=6`).
  Live CUDA kernel execution on `.253` failed at step 0 (`cu_gemm_bf16`
  rejected `gemm_nt {N=8960, K=1536, dtype=bf16}`; `mistrallarge5` requires
  ROCm `libr3d`/`libr4d` ops). Production Radiance hardware validation runs on
  bare-metal dual RX 7900 XTX ROCm (`.252`).
- **MLX:** Passed **8/8** bridge protocol checks against a loopback OpenAI
  upstream (`mlx_lm.server` requires Apple Silicon on macOS).

## Fixes derived from this run

1. **`src/model_adapters/qwen4_35b_a3b.rs`:** Accept `"qwen4_exp_text"`
   alongside `"qwen4_moe_text"` so the dedicated Qwen4 adapter matches both
   upstream Hugging Face configs and vLLM/SGLang `Qwen4Exp` configs.
2. **`distribution/vllm/aimee_vllm/engines.py`:** Append `'w13_weight'` and
   `'w2_weight'` to the default hybrid `cpu_offload_params` list so hybrid MoE
   models offload routed expert weights when `cpu_offload_gb > 0`.
