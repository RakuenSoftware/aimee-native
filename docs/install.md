# Install Aimee Native

Choose the installation path that matches your inference engine. Every path
enrolls the inference host against
[Aimee v1.0.2](https://github.com/RakuenSoftware/aimee/releases/tag/v1.0.2)
over mTLS first, then installs either the Rust multi-engine launcher (Path A),
the signed `v0.3.4` vLLM model plugins (Path B), or all **8** vLLM model
plugins built from source (Path C).

```mermaid
flowchart TD
  Enroll["Step 1: Enroll host with aimee thin client (mTLS)"]
  Enroll --> Choice{"Which inference engine?"}
  Choice -->|"Radiance, llama.cpp, SGLang, MLX, Strata, Basalt (all 8 models)"| PathA["Path A: Build Rust aimee-native binary"]
  Choice -->|"Unmodified vLLM 0.30.0 (5 models on RTX 5080 / CUDA 13.0)"| PathB["Path B: Install signed v0.3.4 offline wheel bundle"]
  Choice -->|"Unmodified vLLM 0.30.0 (all 8 models, including Qwen4, Muse Glimmer, NemoChonk)"| PathC["Path C: Build all 8 vLLM wheels from source"]
```

| Path | Engine | Install artifact | Models covered | Qualification status |
|---|---|---|---|---|
| **[Path A](#path-a-install-the-multi-engine-launcher-aimee-native)** | Radiance, `llama.cpp`, SGLang, MLX, Strata, Basalt | `aimee-native` Rust binary (`distribution/launcher`) | All **8** models | Bare-metal dual RX 7900 XTX (`tp=2`) validated on Radiance for Qwen4-35B-A3B (**2.9.0+**), Muse Glimmer 1.5 30B (**2.11.0+**), and NemoChonk Nano 95B A7B (**2.11.0+**); single RTX 5080 (**96 GiB** RAM LXC) validation covers **8/8** models on `llama.cpp` (`b13546`), **6/8** on SGLang `1.0.1`, **4/4** fitting/MoE packs on Basalt `v0.10.0`, and **2/2** supported models on Strata CUDA `13` ([report](validation/multi-engine-rtx5080-20261220.md)) |
| **[Path B](#path-b-install-the-signed-vllm-model-plugins-v034)** | Unmodified vLLM **0.30.0** | Signed `v0.3.4` offline wheel bundle (**7** wheels) | **5** models (`gemma4-{e2b,e4b,12b,26b}`, `qwen3-8-27b`) | Qualified on single NVIDIA RTX 5080 (CUDA **13.0**, Torch **2.13.0+cu130**, driver **615.71.09+**); all **5** pass live enrolled checks on RTX 5080 (`qwen3-8-27b` via `UD-Q2_K_XL` or CPU offload) |
| **[Path C](#path-c-build-all-8-vllm-model-plugins-from-source)** | Unmodified vLLM **0.30.0** | Source-built wheels (**8** model wheels + runtime + `vllm-gguf-plugin`) | All **8** models (adds `qwen4-35b-a3b`, `muse-glimmer-1.5-30b`, `nemochonk-nano-95b`) | All **8** wheels pass GPU kernel and ABI gates on RTX 5080 (`sm_120`); **5/8** pass live enrolled serving on RTX 5080; `qwen4-35b-a3b`, `muse-glimmer-1.5-30b`, and `nemochonk-nano-95b` have upstream vLLM `0.30.0` loader limits documented in the [RTX 5080 report](validation/multi-engine-rtx5080-20261220.md) |

## Prerequisites for all paths

- **Aimee v1.0.2 or newer with `/v1/native/primitive`.** Aimee **0.4.6** lacks
  this endpoint. Optional `--native-tools` features also require
  `/v1/native/tools`, `/v1/commands/*`, and `/v1/memory/store`. See
  [Aimee compatibility](aimee-compatibility.md).
- **The `aimee` thin client on the inference host.** You run it once to enroll
  the host and obtain its mTLS identity.
- **Local model weights and tokenizer.** Weights never ship in this repository
  or in release archives.
- **Host toolchain by path:**
  - **Path A:** Rust **1.98.1** (pinned in `rust-toolchain.toml`) and a C
    compiler.
  - **Path B:** Linux x86-64 (glibc **2.41+**), `openssl` (used by
    `release-bundle.py` for Ed25519 verification), and CPython **3.12** with an
    isolated virtual environment (`venv`).
  - **Path C:** Rust **1.98.1**, C/C++ compiler, CPython **3.12** with Python C
    headers (`python3.12-dev`), and `setuptools`, `wheel`, `Cython`, and
    `build`.
- **Target OS:** Linux x86-64 for vLLM, Radiance, SGLang, and Basalt; Linux or
  macOS Apple Silicon for `llama.cpp` and Strata; macOS Apple Silicon for
  `mlx_lm.server` (`serve-mlx`).
- **Containers and LXCs:** Expose the host GPU device nodes and driver
  libraries to the guest. In containers without a full CUDA toolkit (`nvcc`):
  - For vLLM, set `VLLM_USE_FLASHINFER_SAMPLER=0` (and `VLLM_USE_DEEP_GEMM=0`
    on FP8 MoE checkpoints) to avoid JIT-compiling FlashInfer or DeepGEMM.
  - For SGLang, set `SGLANG_ENABLE_JIT_DEEPGEMM=0`, pass
    `--fp4-gemm-backend marlin` for NVFP4 checkpoints, and use
    `--enable-paged-experts` (not `--cpu-offload-gb`) for Qwen4-35B-A3B so
    pinned PLE host embeddings stay off the device.

No path requires a Go toolchain, an Aimee source checkout, or a second model on
the Aimee server.

---

## Step 1: Enroll the inference host with Aimee

If this host already has a working enrolled Aimee thin-client profile owned by
the account that will run Aimee Native, skip to your installation path.

1. In Aimee, open **Settings -> Clients** and create a thin-client invitation.
2. On the inference host, enroll the client and verify it can reach Aimee:

```sh
aimee remote set https://<aimee-host>:8743 <bearer_token>
aimee remote status
```

Enrollment writes four files into the profile directory (typically
`~/.config/aimee`, or `/root/.config/aimee` for a root system service):

| Path inside profile | Purpose | Required mode |
|---|---|---|
| `remote.conf` | Endpoint HTTPS URL (line 1) and scoped bearer token (line 2) | `0600`, regular file |
| `tls/client.crt` | Enrolled client certificate (PEM) | `0600`, regular file |
| `tls/client.key` | Enrolled client private key (PEM) | `0600`, regular file |
| `remote-ca.pem` | Optional pinned server leaf certificate (PEM) | `0600`, regular file |

The native client verifies UID ownership (`uid == geteuid()`), regular-file
status (`O_NOFOLLOW`, no symlinks), and owner-only permissions (`mode & 0o077 == 0`)
on every read. If you run Aimee Native under a dedicated service user or
`root`, enroll as that user and harden permissions:

```sh
chmod 0700 /path/to/enrolled-profile /path/to/enrolled-profile/tls
chmod 0600 \
  /path/to/enrolled-profile/remote.conf \
  /path/to/enrolled-profile/tls/client.crt \
  /path/to/enrolled-profile/tls/client.key
[ -f /path/to/enrolled-profile/remote-ca.pem ] && chmod 0600 /path/to/enrolled-profile/remote-ca.pem
```

When `remote-ca.pem` is present, Aimee Native pins the exact server leaf
certificate stored there rather than a broader CA chain.

---

## Path A: Install the multi-engine launcher (`aimee-native`)

Use this path for **Radiance** (`serve-radiance`), **`llama.cpp`**
(`serve-llamacpp`), **SGLang** (`serve-sglang`), **MLX** (`serve-mlx`),
**Strata** (`serve-strata`), or **Basalt** (`serve-basalt`). One Rust binary
serves all **6** HTTP-bridged engines across all **8** supported models.

### 1. Build and install `aimee-native`

```sh
git clone https://github.com/RakuenSoftware/aimee-native.git
cd aimee-native/distribution/launcher
cargo test --locked
cargo build --locked --release --bin aimee-native
sudo install -m 0755 target/release/aimee-native /usr/local/bin/aimee-native
```

Verify the installed binary reports all **8** models and **7** engines:

```sh
aimee-native doctor
```

### 2. Connect to the enrolled Aimee profile

Create an owner-only state directory and bind `aimee-native` to your enrolled
Aimee profile. Put `--root` **before** the subcommand on `aimee-native`
(`aimee-native --root <PATH> <subcommand>`). `connect-aimee` verifies mTLS and
calls `POST /v1/native/primitive` before writing `config.json`. It stores the
profile path, not a copy of the token or private key.

For a system service running as `root` (with the enrolled profile under
`/root/.config/aimee`):

```sh
sudo mkdir -p -m 0700 /var/lib/aimee-native
sudo aimee-native --root /var/lib/aimee-native connect-aimee \
  --aimee-home /root/.config/aimee
```

For a user-level installation, omit `sudo` and point `--root` and
`--aimee-home` at directories owned by your user (for example
`$HOME/.local/share/aimee-native` and `$HOME/.config/aimee`). Passing
`--aimee-home` explicitly avoids ambiguity with `AIMEE_HOME` and
`AIMEE_PROFILE`.

Confirm enrollment status and run a live mTLS primitive fetch before starting
an engine bridge:

```sh
aimee-native --root /var/lib/aimee-native doctor
aimee-native --root /var/lib/aimee-native fetch-primitive "health check" --limit-tokens 256
```

`doctor` should report `connected: true`, and `fetch-primitive` should return a
JSON primitive payload (`"schema": 1`).

### 3. Start the bridge for your engine

Start your upstream inference server first, then launch the matching
`aimee-native` subcommand on loopback (`127.0.0.1:8001`).

- **Radiance** (default upstream `http://127.0.0.1:8000`; add `--native-tools`
  to enable Slot 1 CLI tools and the hybrid read/write loop):

```sh
aimee-native --root /var/lib/aimee-native serve-radiance \
  --listen 127.0.0.1:8001 \
  --radiance-url http://127.0.0.1:8000 \
  --model qwen4-unbound-iq6r \
  --store all \
  --native-tools
```

- **`llama.cpp`** (default upstream `http://127.0.0.1:8080`; start
  `llama-server` with `--slots --slot-save-path /var/lib/aimee-native/slots`
  and use `llama.cpp b13546+` for `nemochonk-nano-95b`):

```sh
mkdir -p -m 0700 /var/lib/aimee-native/slots
aimee-native --root /var/lib/aimee-native serve-llamacpp \
  --listen 127.0.0.1:8001 \
  --llamacpp-url http://127.0.0.1:8080 \
  --model gemma4-12b \
  --slot-id 0 \
  --slot-save-dir /var/lib/aimee-native/slots \
  --store all
```

- **SGLang** (default upstream `http://127.0.0.1:30000`):

```sh
aimee-native --root /var/lib/aimee-native serve-sglang \
  --listen 127.0.0.1:8001 \
  --upstream-url http://127.0.0.1:30000 \
  --store all
```

- **MLX** (`mlx_lm.server` on Apple Silicon macOS, default upstream
  `http://127.0.0.1:8080`):

```sh
aimee-native --root "$HOME/.local/share/aimee-native" serve-mlx \
  --listen 127.0.0.1:8001 \
  --upstream-url http://127.0.0.1:8080 \
  --store all
```

- **Strata** (default upstream `http://127.0.0.1:8080`):

```sh
aimee-native --root /var/lib/aimee-native serve-strata \
  --listen 127.0.0.1:8001 \
  --upstream-url http://127.0.0.1:8080 \
  --store all
```

- **Basalt** (NVIDIA Blackwell, default upstream `http://127.0.0.1:8080`):

```sh
aimee-native --root /var/lib/aimee-native serve-basalt \
  --listen 127.0.0.1:8001 \
  --upstream-url http://127.0.0.1:8080 \
  --store all
```

Pass `--no-warm-on-cold` on `serve-sglang`, `serve-mlx`, `serve-strata`, or
`serve-basalt` to skip the initial 1-token cold prefix warm call and let the
first user turn populate the cache lazily.

### 4. Verify the running bridge

Check health, model listing, live native telemetry, and a chat completion with
no memory text in `messages`:

```sh
curl -sf http://127.0.0.1:8001/health
curl -sf http://127.0.0.1:8001/v1/models
curl -sf http://127.0.0.1:8001/v1/native/telemetry
curl -sf http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma4-12b","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16}'
```

Point Open WebUI, your coding agent, or Aimee's model client at
`http://127.0.0.1:8001/v1`.

### 5. Optional: run under systemd

For a persistent Linux host, run `aimee-native` as a systemd unit under the
same account that owns `/var/lib/aimee-native` and the enrolled Aimee profile:

```ini
[Unit]
Description=Aimee Native Multi-Engine Bridge
After=network-online.target

[Service]
Type=simple
User=root
ExecStart=/usr/local/bin/aimee-native --root /var/lib/aimee-native serve-llamacpp \
  --listen 127.0.0.1:8001 \
  --llamacpp-url http://127.0.0.1:8080 \
  --slot-id 0 \
  --slot-save-dir /var/lib/aimee-native/slots \
  --store all
Restart=on-failure
RestartSec=3
NoNewPrivileges=yes
ProtectSystem=strict
ReadWritePaths=/var/lib/aimee-native

[Install]
WantedBy=multi-user.target
```

For Radiance-specific systemd examples and tuning, see
[Radiance and Qwen4](radiance-qwen4.md). Next guides for Path A:

- **Radiance (all 8 models):** [Radiance guide](radiance.md) and
  [Qwen4-35B-A3B recipe and validation](radiance-qwen4.md)
- **`llama.cpp` (all 8 models):** [`llama.cpp` guide](llamacpp.md)
- **SGLang, MLX, Strata, or Basalt:** [Supported engines](engines.md)
- **In-runtime CLI tools and dialects:** [Native CLI tools](native-tools.md)

---

## Path B: Install the signed vLLM model plugins (`v0.3.4`)

Use this path when **unmodified vLLM 0.30.0** serves one of the **5** models
shipped in release `v0.3.4`. For `qwen4-35b-a3b`, `muse-glimmer-1.5-30b`, or
`nemochonk-nano-95b` on vLLM, use [Path C](#path-c-build-all-8-vllm-model-plugins-from-source).

### Qualified runtime

Release **v0.3.4** is qualified on:

- **OS and Python:** Linux x86-64, CPython **3.12**, glibc **2.41+**
- **GPU stack:** Single NVIDIA RTX 5080, driver **615.71.09+**, Torch
  **2.13.0+cu130**, vLLM **0.30.0**, Triton **3.7.1**, Transformers **5.22.1**,
  GGUF **0.19.0**

Other public vLLM versions are rejected at startup. Release `v0.3.4` does not
qualify ROCm, concurrent requests, streaming, prefix caching, model
compilation, speculative decoding, or multimodal input.

### 1. Fetch and verify the signing key

Download the bundle verifier and the 2026 Ed25519 public key from the immutable
`v0.3.4` tag, then check the key fingerprint before trusting it:

```sh
curl -fLO https://raw.githubusercontent.com/RakuenSoftware/aimee-native/v0.3.4/distribution/release/release-bundle.py
curl -fLO https://raw.githubusercontent.com/RakuenSoftware/aimee-native/v0.3.4/distribution/release/public-keys/2026-ed25519.pub
openssl pkey -pubin -in 2026-ed25519.pub -outform DER | sha256sum
```

Confirm the output matches this pinned SHA-256:

```text
eba95c96cf22f1f2cc76606f851376dad401380fd3bdd54ecfb79d640c2f0eb5
```

Do not trust a public key solely because it arrived inside a downloaded bundle.

### 2. Download and verify the signed bundle

Download the release into a new empty directory. No GitHub login is required.
`release-bundle.py` verifies the Ed25519 signature over `manifest.json` before
downloading any asset, then checks every file size and SHA-256:

```sh
python3 release-bundle.py download \
  --bundle ./aimee-native-0.3.4 \
  --public-key ./2026-ed25519.pub \
  --expected-version 0.3.4
```

The bundle contains **5** model wheels, `aimee-native-runtime`,
`vllm-gguf-plugin` (`0.0.5+triton`), the reproducible source ZIP, and notices.

### 3. Prepare the isolated Python 3.12 and vLLM environment

Install the external GPU and vLLM runtime into an isolated virtual environment
first. The signed installer runs offline (`--no-index --no-deps`) and rejects
non-isolated system interpreters:

```sh
python3.12 -m venv ./venv
./venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 \
  'vllm==0.30.0' 'torch==2.13.0+cu130' 'transformers==5.22.1' \
  'triton==3.7.1' 'gguf==0.19.0'
./venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Confirm Torch prints `2.13.0+cu130`, CUDA `13.0`, and `True` before
continuing.

### 4. Install the verified wheels offline

```sh
python3 release-bundle.py install \
  --bundle ./aimee-native-0.3.4 \
  --public-key ./2026-ed25519.pub \
  --expected-version 0.3.4 \
  --python ./venv/bin/python
```

This re-verifies the manifest signature and every wheel hash, installs all
**7** wheels offline, and runs `pip check`. All **5** model plugins are
co-installable and share one `aimee-native-runtime`, while each serving process
loads one model command:

| Model | Installed command | Qualified GGUF profile |
|---|---|---|
| Gemma4 E2B | `aimee-gemma4-e2b` | `UD-Q4_K_XL` |
| Gemma4 E4B | `aimee-gemma4-e4b` | `UD-Q4_K_XL` |
| Gemma4 12B | `aimee-gemma4-12b` | `UD-Q4_K_XL` |
| Gemma4 26B A4B | `aimee-gemma4-26b` | `Q3_K_M` |
| Qwen 3.8 27B | `aimee-qwen3-8-27b` | `Q4_K_M` (text-only) |

### 5. Connect the model command to Aimee

Use the console command for the model you intend to serve (shown here for
Gemma4 12B). On dedicated model plugins, `--root` must be an **absolute** path
and may appear either before or after `connect-aimee`:

```sh
./venv/bin/aimee-gemma4-12b \
  --root /absolute/path/to/instance \
  connect-aimee \
  --aimee-home /absolute/path/to/enrolled-profile
```

Next, follow [vLLM plugin usage](usage.md) to write `serving.json`, export
`VLLM_API_KEY`, start `serve`, and send the first authenticated canary request.

---

## Path C: Build all 8 vLLM model plugins from source

Use this path when serving **Qwen4 35B A3B**, **Muse Glimmer 1.5 30B**, or
**NemoChonk Nano 95B A7B** on unmodified vLLM **0.30.0**, or when building a
development candidate of all **8** vLLM model wheels from current source.

### 1. Prepare the build and serving environment

Create an isolated Python **3.12** environment with the vLLM **0.30.0** runtime
plus wheel build tools:

```sh
python3.12 -m venv ./venv
./venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 \
  'vllm==0.30.0' 'torch==2.13.0+cu130' 'transformers==5.22.1' \
  'triton==3.7.1' 'gguf==0.19.0' \
  'setuptools>=77,<81' wheel Cython build
```

### 2. Build all 8 model wheels and `aimee-native-runtime`

Clone the repository and run `build-model-plugins.py` into a new output
directory that does not exist beforehand. No model weights are required during
the build:

```sh
git clone https://github.com/RakuenSoftware/aimee-native.git
cd aimee-native
./venv/bin/python distribution/release/build-model-plugins.py \
  --output /absolute/path/to/vllm-wheels --version 0.3.5.dev0
```

This builds `aimee-native-runtime` and all **8** dedicated model wheels, each
with its own isolated Python namespace and bound `libaimee_native.so`:

| Model | Command | Adapter architecture |
|---|---|---|
| Gemma4 E2B | `aimee-gemma4-e2b` | Attention + shared KV layers |
| Gemma4 E4B | `aimee-gemma4-e4b` | Attention + shared KV layers |
| Gemma4 12B | `aimee-gemma4-12b` | Sliding + global Attention |
| Gemma4 26B A4B | `aimee-gemma4-26b` | MoE sliding + global Attention |
| Qwen 3.8 27B | `aimee-qwen3-8-27b` | Hybrid Attention + Gated DeltaNet |
| Qwen4 35B A3B | `aimee-qwen4-35b-a3b` | Hybrid MoE Attention + GDN + PLE |
| Muse Glimmer 1.5 30B | `aimee-muse-glimmer-1-5-30b` | Sliding + full NoPE Attention (52 layers) |
| NemoChonk Nano 95B A7B | `aimee-nemochonk-nano-95b` | Hybrid MoE + GDP + sparse Attention (72 sublayers; supports `params.json` + `tekken.json`) |
| Inkling 2 Mini | `aimee-inkling-2-mini` | Looped MoE sliding + full Attention (24 physical / 48 logical layers; 3 core passes) |
| DeepSeek-V3 / V3.1 / R1 | `aimee-deepseek-v3` | MLA MoE (61 layers, 576-dim compressed latent KV, YaRN) |
| DeepSeek-V3.2 | `aimee-deepseek-v3-2` | MLA + DSA Lightning Indexer MoE (61 layers, top-2048 sparse) |
| DeepSeek-V4 Flash | `aimee-deepseek-v4-flash` | MLA + DSA + HC MoE (43 layers, 256 experts, top-1024 sparse) |
| DeepSeek-V4 Pro | `aimee-deepseek-v4-pro` | MLA + DSA + HC MoE (61 layers, 384 experts, top-1024 sparse) |
| MiniMax-M3.1-Flash | `aimee-minimax-m3-1-flash` | Block-sparse GQA MoE (60 layers, 128 experts, partial RoPE 0.5) |
| MiniMax-M4 | `aimee-minimax-m4` | MSA2 block-sparse GQA MoE (68 layers, 384 experts, partial RoPE 0.25) |
| GLM-5.3-Flash | `aimee-glm-5-3-flash` | Hybrid KDA linear + sparse NoPE MLA MoE (45 layers: 34 KDA + 11 MLA, 288 experts) |
| GLM-5.4 | `aimee-glm-5-4` | Looped MLA + DSA MoE (78 physical / 106 logical layers, 256 experts) |

### 3. Install the wheels and verify the environment

Install the **9** built wheels plus `vllm-gguf-plugin` (`0.0.5+triton` for
GGUF checkpoints), then run the weightless installation check (**105** checks
across all **8** plugins):

```sh
./venv/bin/python -m pip install --no-deps --force-reinstall \
  /absolute/path/to/vllm-wheels/wheels/*.whl \
  distribution/release/github/v0.3.4/vllm_gguf_plugin-0.0.5+triton-py3-none-any.whl
./venv/bin/python -m pip check
./venv/bin/python scripts/validation/installed-models.py \
  --expected-version 0.3.5.dev0 --output /tmp/installed-models.json
```

Optional GPU kernel verification on your target card (checks bit-exact decoder
and attention kernels for each wheel):

```sh
for pkg in aimee_gemma4_e2b aimee_gemma4_e4b aimee_gemma4_12b aimee_gemma4_26b \
           aimee_qwen3_8_27b aimee_qwen4_35b_a3b aimee_muse_glimmer_1_5_30b \
           aimee_nemochonk_nano_95b; do
  lib=$(./venv/bin/python -c "import $pkg, pathlib; print(pathlib.Path($pkg.__file__).parent / 'native/libaimee_native.so')")
  ./venv/bin/python distribution/vllm/tests/portable_gpu.py \
    --package "$pkg" --library "$lib" --output "/tmp/portable-${pkg}.json"
done
```

Connect your chosen plugin with `connect-aimee` (same command as Path B Step 5),
then configure and run `serve` using [vLLM plugin usage](usage.md). For release
finalization, third-party notice bundling, and audit scripts, see
[Development](development.md#build-all-eight-vllm-model-wheels).

---

## Installation troubleshooting

| Error or symptom | Cause | Fix |
|---|---|---|
| `Aimee thin-client credential must be an owner-only regular file` | Profile file is group/world-readable, a symlink, or owned by another UID | Run `chmod 0700` on the profile and `tls/` dirs, `chmod 0600` on `remote.conf`, `tls/client.crt`, `tls/client.key`, and `remote-ca.pem`, and match the runtime UID |
| TLS handshake or certificate error with `remote-ca.pem` | `remote-ca.pem` holds a CA bundle instead of the pinned server leaf certificate, or the server certificate rotated | Re-enroll with `aimee remote set` or update `remote-ca.pem` to the exact server leaf PEM |
| `unexpected argument '--root'` on `aimee-native` | `--root` was placed after the subcommand | Place `--root` before the subcommand: `aimee-native --root /var/lib/aimee-native connect-aimee ...` |
| `plugin root must be absolute` on `aimee-<model>` | A relative `--root` path was passed to a model plugin | Pass an absolute path such as `--root /var/lib/aimee-gemma4-12b` |
| `installation requires an isolated virtual environment` | `release-bundle.py install` was pointed at system Python | Create a `python3.12 -m venv` and pass `--python ./venv/bin/python` |
| `enrolled model serving requires VLLM_API_KEY` | `VLLM_API_KEY` is unset or empty | Export a non-empty `VLLM_API_KEY` before running `aimee-<model> serve` |
| FlashInfer sampler JIT error (`find_cuda_home` / missing `nvcc`) inside a container | Container has NVIDIA driver libraries but no CUDA toolkit `nvcc` | Export `VLLM_USE_FLASHINFER_SAMPLER=0` before starting `aimee-<model> serve` |
| `llama-server /slots/0?action=save failed: HTTP 404` or `501` | `llama-server` was started without slot persistence | Pass `--slots --slot-save-path /var/lib/aimee-native/slots` to `llama-server` |
| `unknown model architecture: 'nemochonk'` in `llama-server` | Older `llama.cpp` binary | Upgrade `llama-server` to `b13546` or newer |
| Unsupported vLLM version at startup | Installed vLLM does not match **0.30.0** | Install `vllm==0.30.0` in the isolated Python **3.12** venv |

---

## Upgrades and rollback

- **Multi-engine launcher (Path A):** Stop the systemd service, rebuild
  `target/release/aimee-native`, replace `/usr/local/bin/aimee-native`, and
  start the service again. Static bank IDs (`aimee-static-<20-hex>`) are
  deterministic hashes of the model, instructions, and tool-bank digest; the
  upstream engine re-warms any missing bank on the next request.
- **vLLM plugins (Path B and Path C):** Stop the running model first. Keep the
  previous verified bundle directory, virtual environment, `serving.json`, and
  instance root intact. Install the new verified bundle into a fresh virtual
  environment, reconnect, and verify readiness with an authenticated canary
  request.
- **Rollback for vLLM plugins:** Reinstall the previous verified bundle by
  passing its exact `--expected-version` to `release-bundle.py install`, or
  switch back to the retained virtual environment. `pip` replacement is not
  atomic: if `pip` fails mid-install, stop serving, fix the runtime issue, and
  reinstall a complete verified bundle. Never copy a prepared bank across
  different models, checkpoints, or precision profiles.
- **Uninstall:** Stop the service, remove `/usr/local/bin/aimee-native` or the
  virtual environment, and delete the instance state directory
  (`/var/lib/aimee-native` or `--root`). Leave your enrolled `~/.config/aimee`
  profile intact if you still use the `aimee` CLI on that host, or revoke the
  client in Aimee (**Settings -> Clients**).

See [Release 0.3.4](releases/0.3.4.md) for the signed release manifest and
[Development](development.md) for full contributor test suites and release
finalization.
