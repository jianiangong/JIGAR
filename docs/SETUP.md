# Single-image setup

## 1. Install the runtime

The installer fetches five [pinned source archives](../install/sources.json) and installs the packages in the lockfile. Review the [applicable terms](../THIRD_PARTY.md) before running it. The [Hunyuan3D-2.1 agreement](../licenses/Hunyuan3D-2.1-LICENSE.txt) limits the territory in which covered materials and outputs may be used.

Use Linux x86-64 with Python 3.10 or later and either pip or a recent uv. The installer uses a local copy of uv when bootstrapping with pip. Run these commands from the source checkout. No Conda activation is necessary.

```bash
python3 install.py --gpu 0
```

The installer creates a Python 3.11 virtual environment in `.venv/`, resolves the [pinned packages](../requirements.lock), verifies five [source archives](../install/sources.json) and writes [the configuration template](../configs/machine.example.json) to `configs/local.json` on first use. The model stages run sequentially as separate processes using the same interpreter. Set `--gpu` to an available GPU index to test CUDA, torchvision NMS, torch-scatter, torch-cluster and spconv. Without this flag, the installer checks imports only.

- The reference machine uses an RTX 4090 with 24 GiB of VRAM. Use a BF16-capable NVIDIA GPU and a driver compatible with the PyTorch 2.11.0 CUDA 12.8 binaries. The host also needs OpenGL, EGL and GLib runtime libraries. FLUX uses CPU offload and requires free system RAM.
- The environment took about 8.1 GiB in the reference installation. Model files used at inference total about 54 GB including the assembled U0. Allow additional space for the original DiT, update files, installation caches and temporary files.
- Package downloads use PyPI, PyTorch and PyG. Source archives come from GitHub. The installer checks SHA-256 before unpacking them. Rerun the command after an interrupted download. Existing source trees with a different revision are preserved. Back up local WiLoR files before moving a checkout.
- `python3 install.py --check --gpu 0` repeats the runtime checks without installing packages or loading checkpoints. `python3 install.py --offline` reuses local caches if uv, Python 3.11, packages and source archives are already available. A clean network install needs access to all the hosts above.
- `pip install -e .` installs the lightweight controller only. Use the installer for inference. A working Python environment is independent of model access.

## 2. Place the model files

Use trusted original files obtained under each provider's terms. See [third-party materials](../THIRD_PARTY.md). The installer does not request access to gated models or transfer any input images.

### WiLoR and MANO

The [WiLoR checkout](https://github.com/rolpotamias/WiLoR) supplies the model configuration and mean parameters. Place the [WiLoR weights](https://huggingface.co/spaces/rolpotamias/WiLoR/tree/main/pretrained_models) and the authorized [MANO](https://mano.is.tue.mpg.de/) right hand model at the following paths. JIGAR and WiLoR share the same MANO file.

```text
external/WiLoR/pretrained_models/detector.pt
external/WiLoR/pretrained_models/wilor_final.ckpt
external/WiLoR/mano_data/MANO_RIGHT.pkl
```

### Hugging Face models

Use one Hugging Face cache for all four models. The default is `~/.cache/huggingface`. To use a different location, set `hf_home` in `configs/local.json` to the directory **containing** `hub/`. Preserve `hub/models--…/refs/main`, `snapshots/` and `blobs/` including any symlinks. The following revisions identify the snapshots used in the reference run.

| Model | Files needed | Reference revision |
| --- | --- | --- |
| [SAM 3](https://huggingface.co/facebook/sam3) | `sam3.pt`, `config.json` | `3c879f39826c281e95690f02c7821c4de09afae7` |
| [FLUX.2 dev 4-bit](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit) | Complete 4-bit pipeline | `c30ad107542e63f222f864a8de510204394fb18a` |
| [DINOv2-large](https://huggingface.co/facebook/dinov2-large) | Model and configuration | `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c` |
| [Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) | `hunyuan3d-dit-v2-1/model.fp16.ckpt` for preparation and `hunyuan3d-vae-v2-1/` for inference | `0b94677654c57bb9a6b6845cd7b704ccf551d327` |

An existing ShapeVAE at `~/.cache/hy3dgen/tencent/Hunyuan3D-2.1/hunyuan3d-vae-v2-1/` also works. For legacy machines, an explicit `flux_cache` keeps FLUX under `<flux_cache>/huggingface` and SAM 3 in the process's default Hugging Face cache. Existing per-stage `python` overrides are supported. Omit both keys for a new installation.

### JIGAR weights

Use the [weight guide](WEIGHTS.md) to download and verify all three files. The [Hugging Face download](https://huggingface.co/jianiankarl/JIGAR) places them directly in the default directory shown below. Public access is pending. The guide also covers installations from authorized local copies.

```text
weights/jigar/
├── u0.safetensors
├── jig.safetensors
└── split.safetensors
```

Run the following command to verify the three files and assemble the model on CPU from your authorized DiT checkpoint.

```bash
.venv/bin/python prepare_weights.py
```

The result uses about 12.23 GB under `.jigar/models/`. Use `--official` to specify an uncached DiT file. Use `--check` to verify a completed setup. The [weight guide](WEIGHTS.md) explains the file hashes, input paths and cache controls.

## 3. Check one image

If you have a matching image and replay file, verify the local paths without a VLM key. The repository includes neither file. Remove `--check` to run inference.

```bash
.venv/bin/python infer.py --image demo/example.png --replay demo/response.json --check
```

For a new image, configure `vlm.model`, `vlm.base_url` and `vlm.api_key_env` in `configs/local.json` for an OpenAI-compatible vision service. The example model name comes from a previous run. Choose a model available to your account. Export the named credential in your shell and keep the secret out of JSON.

```bash
.venv/bin/python infer.py --image photo.jpg --live-vlm --check
```

This preflight checks the image, local model paths, stage inputs and credential presence. It makes no API requests. Running with `--live-vlm` without `--check` sends the photograph and completion review images to your provider. See [inference and output](../README.md) for details.

## Maintaining the environment

The [direct packages](../install/requirements.in) and [source manifest](../install/sources.json) are the inputs for dependency updates. The release uses uv 0.14.0. To refresh the lock on Linux x86-64, run the following from the repository root with uv on PATH. Retest the GPU checks and one complete image after any change.

```bash
uv pip compile --python 3.11 --torch-backend cu128 --no-header --no-annotate install/requirements.in -o requirements.lock
```
