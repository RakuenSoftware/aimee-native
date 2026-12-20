# Install Aimee Native

Choose the installation path that matches your inference engine. Every path
enrolls the inference host against **Aimee v1.0.2** first, then installs either
the Rust multi-engine launcher (for Radiance, `llama.cpp`, SGLang, MLX, Strata,
or Basalt) or the signed `v0.3.4` vLLM model plugins.

```mermaid
flowchart TD
  Enroll["Step 1: Enroll host with aimee thin client (mTLS)"]
  Enroll --> Choice{"Which inference engine?"}
  Choice -->|"Radiance, llama.cpp, SGLang, MLX, Strata, Basalt (all 8 models)"| PathA["Path A: Build Rust aimee-native binary (distribution/launcher)"]
  Choice -->|"Unmodified vLLM 0.30.0 (5 models on RTX 5080 / CUDA 13.0)"| PathB["Path B: Install signed v0.3.4 offline wheel bundle"]
  Choice -->|"Unmodified vLLM 0.30.0 with Qwen4, Muse Glimmer, NemoChonk, or custom build (all 8 models)"| Dev["Build vLLM model wheels from source (docs/development.md)"]
```

| Path | Engine | Install artifact | Qualification status |
|---|---|---|---|
| **Path A: Multi-engine launcher** | Radiance, `llama.cpp`, SGLang, MLX, Strata, Basalt | `aimee-native` Rust binary built from `distribution/launcher` (supports all **8** models) | Dual RX 7900 XTX (`tp=2`) validated on Radiance for Qwen4-35B-A3B (**2.9.0+**), Muse Glimmer 1.5 30B (**2.11.0+**), and NemoChonk Nano 95B A7B (**2.11.0+**); other pairs need local qualification |
| **Path B: vLLM model plugins** | Unmodified vLLM **0.30.0** | Signed `v0.3.4` offline wheel bundle (**5** model plugins + runtime + GGUF loader) | Qualified on single NVIDIA RTX 5080 (CUDA **13.0**, Torch **2.13.0**) |

## Prerequisites for both paths

- **Aimee v1.0.2 or newer with `/v1/native/primitive`.** Aimee **0.4.6** lacks
  this endpoint. Optional `--native-tools` features also require
  `/v1/native/tools`, `/v1/commands/*`, and `/v1/memory/store`.
- **The `aimee` thin client on the inference host.** You run it once to enroll
  the host and obtain its mTLS identity.
- **Local model weights and tokenizer.** Weights never ship in this repository
  or in release archives.
- **Target OS:** Linux x86-64 for vLLM and Radiance; macOS Apple Silicon works
  for `serve-mlx` and `serve-llamacpp` when built from source.

## Step 1: Enroll the inference host with Aimee

If this host already has a working enrolled Aimee thin-client profile, skip to
Path A or Path B.

1. In Aimee, open **Settings -> Clients** and create a thin-client invitation.
2. On the inference host, enroll the client and verify it can reach Aimee:

```sh
aimee remote set https://<aimee-host>:8743 <bearer_token>
aimee remote status
```

Enrollment writes `remote.conf`, `tls/client.crt`, `tls/client.key`, and
`remote-ca.pem` (when server pinning is configured) into the profile directory,
typically `~/.config/aimee`.

Keep every file in that profile regular and owner-only (`chmod 0600`). The
native client checks file ownership and permissions on every read and refuses
symlinks or group/world-readable credentials. The user account that runs the
service must own those files.

---

## Path A: Install the multi-engine launcher (`aimee-native`)

Use this path for **Radiance** (`serve-radiance`), **`llama.cpp`**
(`serve-llamacpp`), **SGLang** (`serve-sglang`), **MLX** (`serve-mlx`),
**Strata** (`serve-strata`), or **Basalt** (`serve-basalt`). One binary serves
all **6** HTTP-bridged engines across all **8** supported models.

### Requirements

- **Rust 1.98.1** (pinned in `rust-toolchain.toml`) and a C compiler.
- A running upstream inference server (for example Radiance on `:8000`,
  `llama-server` on `:8080`, or SGLang on `:30000`).

### 1. Build and install `aimee-native`

```sh
git clone https://github.com/RakuenSoftware/aimee-native.git
cd aimee-native/distribution/launcher
cargo test
cargo build --release --bin aimee-native
sudo install -m 0755 target/release/aimee-native /usr/local/bin/aimee-native
```

### 2. Connect to the enrolled Aimee profile

Create an owner-only state directory and bind `aimee-native` to your enrolled
Aimee profile. `connect-aimee` verifies mTLS and calls `/v1/native/primitive`
before writing `config.json`. It stores the profile path, not a copy of the
token or private key.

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

Check enrollment status and test a live primitive fetch before starting an
engine bridge:

```sh
aimee-native --root /var/lib/aimee-native doctor
aimee-native --root /var/lib/aimee-native fetch-primitive "health check" --limit-tokens 256
```

### 3. Start and verify the bridge

For **Radiance** (default upstream `http://127.0.0.1:8000`; add
`--native-tools` to enable Slot 1 CLI tools and the hybrid read/write loop):

```sh
aimee-native --root /var/lib/aimee-native serve-radiance \
  --listen 127.0.0.1:8001 \
  --radiance-url http://127.0.0.1:8000 \
  --model qwen4-unbound-iq6r \
  --store all \
  --native-tools
```

For **`llama.cpp`** (default upstream `http://127.0.0.1:8080`, started with
`--slot-save-path`):

```sh
aimee-native --root /var/lib/aimee-native serve-llamacpp \
  --listen 127.0.0.1:8001 \
  --llamacpp-url http://127.0.0.1:8080 \
  --model gemma4-12b \
  --slot-id 0 \
  --slot-save-dir /var/lib/aimee-native/slots \
  --store all
```

Check health, model listing, and live native telemetry through the bridge:

```sh
curl -sf http://127.0.0.1:8001/health
curl -sf http://127.0.0.1:8001/v1/models
curl -sf http://127.0.0.1:8001/v1/native/telemetry
```

Next, follow the guide for your engine or feature:

- **Radiance (all 8 models):** [Radiance guide](radiance.md) and
  [Qwen4-35B-A3B recipe and validation](radiance-qwen4.md)
- **`llama.cpp` (all 8 models):** [`llama.cpp` guide](llamacpp.md)
- **SGLang, MLX, Strata, or Basalt:** [Supported engines](engines.md)
- **In-runtime CLI tools and dialects:** [Native CLI tools](native-tools.md)

---

## Path B: Install the signed vLLM model plugins (`v0.3.4`)

Use this path when **unmodified vLLM 0.30.0** serves one of the **5** models
shipped in release `v0.3.4`. `aimee-qwen4-35b-a3b`,
`aimee-muse-glimmer-1-5-30b`, and `aimee-nemochonk-nano-95b` are built from
source via [Development](development.md) and are not in the immutable `v0.3.4`
bundle.

### Qualified runtime

Release **v0.3.4** is qualified on:

- **OS and Python:** Linux x86-64, CPython **3.12**, glibc **2.41+**
- **GPU stack:** Single NVIDIA RTX 5080, driver **615.71.09**, Torch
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
`release-bundle.py` checks the Ed25519 signature over `manifest.json` before
downloading any asset, then verifies every file size and SHA-256:

```sh
python3 release-bundle.py download \
  --bundle ./aimee-native-0.3.4 \
  --public-key ./2026-ed25519.pub \
  --expected-version 0.3.4
```

The bundle contains all **5** `v0.3.4` model wheels, `aimee-native-runtime`,
`vllm-gguf-plugin` (`0.0.5+triton`), the reproducible source ZIP, and licenses.

### 3. Prepare the Python 3.12 and vLLM environment

Install the external GPU and vLLM runtime in an isolated virtual environment
first. The signed bundle installs offline and does not install or replace
Torch, CUDA, or vLLM.

```sh
python3.12 -m venv ./venv
./venv/bin/python -m pip install \
  'vllm==0.30.0' 'torch==2.13.0' 'transformers==5.22.1' \
  'triton==3.7.1' 'gguf==0.19.0'
./venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Confirm that Torch reports CUDA `13.0` and `True` for GPU availability before
continuing. Inside a container, expose the host NVIDIA driver and CUDA
libraries to the guest.

### 4. Install the verified wheels offline

```sh
python3 release-bundle.py install \
  --bundle ./aimee-native-0.3.4 \
  --public-key ./2026-ed25519.pub \
  --expected-version 0.3.4 \
  --python ./venv/bin/python
```

This command re-verifies the manifest signature and every wheel hash, installs
all **7** wheels offline, and runs `pip check`. All **5** model plugins are
co-installable and share one `aimee-native-runtime`, while each serving process
loads exactly one model command:

| Model | Installed command | Qualified GGUF profile |
|---|---|---|
| Gemma4 E2B | `aimee-gemma4-e2b` | `UD-Q4_K_XL` |
| Gemma4 E4B | `aimee-gemma4-e4b` | `UD-Q4_K_XL` |
| Gemma4 12B | `aimee-gemma4-12b` | `UD-Q4_K_XL` |
| Gemma4 26B A4B | `aimee-gemma4-26b` | `Q3_K_M` |
| Qwen 3.8 27B | `aimee-qwen3-8-27b` | `Q4_K_M` (text-only) |

### 5. Connect the model command to Aimee

Use the console command for the model you intend to serve (shown here for
Gemma4 12B):

```sh
./venv/bin/aimee-gemma4-12b \
  --root /absolute/path/to/instance \
  connect-aimee \
  --aimee-home /absolute/path/to/enrolled-profile
```

Next, follow [vLLM plugin usage](usage.md) to write `serving.json`, set
`VLLM_API_KEY`, start the server, and send the first canary request.

---

## Upgrades and rollback

- **Multi-engine launcher:** Stop the systemd service, rebuild
  `target/release/aimee-native`, replace `/usr/local/bin/aimee-native`, and
  start the service again. Static bank IDs (`aimee-static-<20-hex>`) are
  deterministic hashes of the model, instructions, and tool-bank digest; the
  upstream engine re-warms any missing bank on the next request.
- **vLLM plugins:** Stop the running model first. Keep the previous verified
  bundle directory, virtual environment, `serving.json`, and instance root
  intact. Install the new verified bundle into a fresh virtual environment,
  reconnect, and verify readiness with an authenticated canary request.
- **Rollback for vLLM plugins:** Reinstall the previous verified bundle by
  passing its exact `--expected-version` to `release-bundle.py install`, or
  switch back to the retained virtual environment. `pip` replacement is not
  atomic: if `pip` fails mid-install, stop serving, fix the runtime issue, and
  reinstall a complete verified bundle. Never copy a prepared bank across
  different models, checkpoints, or precision profiles.

See [Release 0.3.4](releases/0.3.4.md) for the full release manifest and
[Development](development.md) to build all **8** model wheels from source.
