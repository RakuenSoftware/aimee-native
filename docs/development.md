# Build and test Aimee Native

End users do not need a Go toolchain or an Aimee source checkout. For
production setup, follow [Installation](install.md). This guide is for
contributors building from source, running CPU and GPU test suites, extending
engines or model dialects, or packaging vLLM model wheels.

## Repository component map

```mermaid
flowchart TB
  subgraph Launcher["distribution/launcher/ (Rust crate)"]
    Bin["aimee-native + aimee-model-client"]
    Eng["engine/ (http_bridge, radiance, llamacpp, prefix_cache, vllm)"]
    Tools["native_tools.rs (5 dialects, hybrid loop, ReadResultCache, telemetry)"]
    Auth["thin_client.rs + primitive.rs + model_broker.rs"]
    Bin --> Eng
    Eng --> Tools
    Eng --> Auth
  end

  subgraph Core["src/ (Root Rust crate)"]
    Adapters["model_adapters/ (8 dedicated ABI adapters)"]
    Store["native_store, compact_memory, vllm_runtime"]
    Adapters --> Store
  end

  subgraph PyVllm["distribution/vllm/ (Python runtime)"]
    RT["aimee_native_runtime (engines.py, admission, worker, preparation)"]
    Wheels["distribution/release/build-model-plugins.py -> 8 model wheels + runtime wheel"]
    RT --> Wheels
    Core -->|"libaimee_native.so per adapter"| Wheels
    Launcher -->|"aimee-model-client binary"| Wheels
  end

  subgraph Research["Research-only (separate from enrolled serving)"]
    Go["cmd/ + memory/sparse/ (Go 1.26.7 + pinned historical Aimee commit)"]
    PyRef["integrations/qwen_aimee/ + benchmarks/"]
  end
```

## Toolchain

- **Rust:** **1.98.1**, pinned by `rust-toolchain.toml`, with locked
  dependencies in `Cargo.lock` and `distribution/launcher/Cargo.lock`.
- **Python:** **3.12** for vLLM plugin wheels and packaging tests.
- **C/C++ compiler:** Required for Rust crates, Cython wheel builds, and
  Triton kernel compilation.
- **Go (optional, research tools only):** **1.26.7**, plus a sibling Aimee
  checkout containing the historical commit in
  [dependencies/aimee-source.json](../dependencies/aimee-source.json).

## CPU tests (no model weights or Aimee checkout)

These commands match `.github/workflows/ci.yml`:

```sh
cargo test --locked --no-default-features

for f in adapter-gemma4-e2b adapter-gemma4-e4b adapter-gemma4-12b \
         adapter-gemma4-26b adapter-qwen3-8-27b adapter-qwen4-35b-a3b \
         adapter-muse-glimmer-1-5-30b adapter-nemochonk-nano-95b \
         adapter-inkling-2-mini adapter-deepseek-v3 adapter-deepseek-v3-2 \
         adapter-deepseek-v4-flash adapter-deepseek-v4-pro \
         adapter-minimax-m3-1-flash adapter-minimax-m4 \
         adapter-glm-5-3-flash adapter-glm-5-4; do
  cargo check --locked --lib --no-default-features --features "vllm-client,$f"
done

cargo test --manifest-path distribution/launcher/Cargo.toml --locked --features model-plugin-client
cargo clippy --manifest-path distribution/launcher/Cargo.toml --locked --all-targets --features model-plugin-client -- -D warnings

python3 -m unittest discover -s distribution/release -p 'test_*.py' -v
PYTHONPATH=distribution/vllm:distribution/release python3 -m unittest -v \
  distribution/vllm/tests/test_engines.py \
  distribution/vllm/tests/test_selection.py \
  distribution/vllm/tests/test_cli.py
python3 scripts/validation/docs.py
```

To run focused launcher tests for the multi-engine HTTP bridges (`radiance`,
`llamacpp`, `prefix_cache`, `http_bridge`) or the Native CLI tool subsystem:

```sh
cargo test --manifest-path distribution/launcher/Cargo.toml --locked engine
cargo test --manifest-path distribution/launcher/Cargo.toml --locked native_tools
```

### Complete CPU structural suite and Go research tools

The tiny-Qwen structural tests need a disposable Python environment with CPU
Torch (`torch==2.14.0` from PyTorch's CPU index), `transformers==5.17.0`, and
`safetensors`. Keep this separate from any GPU vLLM serving environment.

The Go research helpers read an isolated extraction of the historical Aimee
commit without altering your sibling `../aimee` checkout:

```sh
python3 scripts/prepare-research-dependency.py --source-checkout ../aimee
bash scripts/validation/cpu.sh
```

`prepare-research-dependency.py` extracts only `server-go` into
`.local/aimee-research-ad3585ac` and records the commit marker. `cpu.sh` runs
Rust runtime and launcher tests, builds all **6** Go commands and the fixture
issuer, runs Go race tests, and executes the Python adapter, packaging, and
disposable mTLS suites.

## Portable vLLM bridge tests (CPU and GPU)

The source bridge's CPU suite requires Triton **3.7.1** and the portable Rust
shared library:

```sh
export PYTHON_INCLUDE="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')"
cargo build --locked --lib --no-default-features --features vllm-portable
python3 scripts/validation/bridge-cpu.py \
  --library target/debug/libaimee_native.so --output .local/bridge-cpu.json
```

CPU fixture checks do not qualify a GPU runtime. Inside the qualified GPU and
vLLM **0.30.0** environment, run the GPU bridge gate (which fails if any test
skips) and the installed-library kernel check:

```sh
python3 scripts/validation/bridge-gpu.py \
  --library target/debug/libaimee_native.so --output .local/bridge-gpu.json

python3 distribution/vllm/tests/portable_gpu.py \
  --package aimee_gemma4_12b \
  --library /path/to/site-packages/aimee_gemma4_12b/native/libaimee_native.so \
  --output .local/portable-gemma4-12b.json
```

Repeat `portable_gpu.py` for each installed model package. To check device
kernel compilation across the declared architecture matrix without claiming
execution:

```sh
PYTHONPATH=distribution/vllm python3 distribution/vllm/tests/portable_compile.py \
  --output .local/kernel-compile.json
```

The development `_model.py` binding is unbound and refuses enrolled serving;
production serving always runs through a dedicated installed model wheel. For
the separate standalone Rust Qwen/libtorch research server, see
[Rust runtime](rust-runtime.md).

## Adding an inference engine or model dialect

Shared engine and dialect abstractions keep backend code out of individual
model plugins:

- **Automatic prefix-caching engine (Rust):** Add a `PrefixCacheProfile`
  constant in `distribution/launcher/src/engine/prefix_cache.rs` and wire a
  `ProxyEngineCommand` variant in `engine/mod.rs`. Both `aimee-native` and
  `aimee-model-client` pick up the new subcommand automatically.
- **Custom HTTP-bridged engine (Rust):** Implement `InferenceEngine` and
  `BridgeBackend` in `distribution/launcher/src/engine/<name>.rs`, reusing
  `serve_bridge`, `ModelBankLru`, `compute_static_bank_identity`, and
  `attach_ephemeral_slot2_tail`.
- **Python plugin registry:** Subclass `EngineClient` (or `BridgeEngineClient`
  / `PrefixCacheEngineClient`) in `distribution/vllm/aimee_vllm/engines.py` and
  register it with `register_engine`.
- **New model across all engines (including vLLM):** Declare a `ModelSpec` in
  `src/model_adapters/<model>.rs` using `define_model_adapter!`, add its
  `adapter-<id>` feature to `Cargo.toml` and `src/model_adapters/mod.rs`, add
  its fixture to `distribution/vllm/tests/model_configs/`, register the adapter
  ID in `distribution/launcher/src/engine/mod.rs` (`SUPPORTED_MODELS`),
  `distribution/vllm/aimee_vllm/engines.py` (`SUPPORTED_MODELS`), and
  `distribution/release/model_plugin_layout.py` (`MODELS`), and wire its tool
  dialect in `distribution/launcher/src/native_tools.rs` (`ModelToolDialect`).

## Build all eight vLLM model wheels

Build in a clean Python **3.12** environment with Cython, setuptools, wheel,
and Python C headers. No model weights are required. The output directory must
not exist beforehand.

```sh
python3 -m pip install 'setuptools>=77,<81' wheel Cython build
python3 distribution/release/build-model-plugins.py \
  --output /absolute/path/to/new-build --version 0.3.4.dev0
```

This emits all **17** model wheels (`gemma4-e2b`, `gemma4-e4b`, `gemma4-12b`,
`gemma4-26b`, `qwen3-8-27b`, `qwen4-35b-a3b`, `muse-glimmer-1.5-30b`,
`nemochonk-nano-95b`, `inkling-2-mini`, `deepseek-v3`, `deepseek-v3.2`,
`deepseek-v4-flash`, `deepseek-v4-pro`, `minimax-m3.1-flash`, `minimax-m4`,
`glm-5.3-flash`, `glm-5.4`) and `aimee-native-runtime` with `AGPL-3.0-only` metadata,
independent namespaces, and dedicated Rust adapter libraries.

Finalize with the reviewed `vllm-gguf-plugin` wheel and exact third-party
notice bundle, then audit all **8** models explicitly:

```sh
python3 distribution/release/finalize-model-plugins.py \
  --wheels /absolute/path/to/new-build/wheels \
  --dependency /path/to/reviewed/vllm_gguf_plugin-0.0.5+triton-py3-none-any.whl \
  --notices /path/to/exact-notice-bundle \
  --output /absolute/path/to/final-wheels \
  --models gemma4-12b gemma4-26b qwen3-8-27b gemma4-e2b gemma4-e4b \
           qwen4-35b-a3b muse-glimmer-1.5-30b nemochonk-nano-95b inkling-2-mini \
           deepseek-v3 deepseek-v3.2 deepseek-v4-flash deepseek-v4-pro \
           minimax-m3.1-flash minimax-m4 glm-5.3-flash glm-5.4

python3 distribution/release/audit-model-plugins.py \
  --wheels /absolute/path/to/final-wheels --output /path/to/audit.json \
  --models gemma4-12b gemma4-26b qwen3-8-27b gemma4-e2b gemma4-e4b \
           qwen4-35b-a3b muse-glimmer-1.5-30b nemochonk-nano-95b inkling-2-mini \
           deepseek-v3 deepseek-v3.2 deepseek-v4-flash deepseek-v4-pro \
           minimax-m3.1-flash minimax-m4 glm-5.3-flash glm-5.4
```

After installing the finalized set into a fresh qualified environment and
running `pip check`, verify ABI, namespaces, and entry points without weights:

```sh
python3 scripts/validation/installed-models.py \
  --expected-version 0.3.4.dev0 --output .local/installed-models.json
```

Rebuilt binaries require their own corresponding source archive, hashes,
signatures, and GPU qualification; archived wheel hashes never certify rebuilt
source.

## Validate against a live Aimee v1.0.2 release

Use a disposable host. `scripts/validation/aimee-release.py` starts a randomly
named Compose stack from a clean Aimee v1.0.2 checkout, populates synthetic
personal memory, runs enrollment, retrieval, correction, restart, and
revocation checks, and tears down the stack with its volumes. Pull the images
first and build the launcher:

```sh
cargo build --manifest-path distribution/launcher/Cargo.toml --locked --features model-plugin-client --bins
python3 scripts/validation/aimee-release.py \
  --aimee-source /path/to/clean/aimee-v1.0.2 \
  --launcher "$PWD/distribution/launcher/target/debug/aimee-native" \
  --application-image ghcr.io/rakuensoftware/aimee:1.0.2 \
  --postgres-image ghcr.io/rakuensoftware/aimee-postgres:1.0.2 \
  --embedder-image ghcr.io/rakuensoftware/aimee-embedder-a25m:latest \
  --output /absolute/path/to/new-evidence
```

- **Check all installed plugin bindings:** Pass
  `--installed-packages /path/to/venv/lib/python3.12/site-packages`.
- **Add GPU model serving checks:** Pass
  `--serving-profiles /absolute/path/to/profiles.json` (a JSON array of
  `serving.json` objects pointing to local checkpoints) with the venv's `bin`
  directory on `PATH`. The gate hashes every GGUF before startup, runs each
  profile sequentially in private `/tmp/ang-*` directories, and terminates each
  model on exit or failure.

Public JSON reports omit credentials. Startup logs stay under `TMPDIR`; delete
that scratch directory after inspecting any failure.
