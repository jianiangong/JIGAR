# Single-image setup

## 1. Install the runtime

The installer fetches five [pinned source archives](../install/sources.json) and installs the packages in the lockfile. Review the [applicable terms](../THIRD_PARTY.md) before running it. The [Hunyuan3D-2.1 agreement](../licenses/Hunyuan3D-2.1-LICENSE.txt) limits the territory in which covered materials and outputs may be used.

On Linux x86-64, open a shell with Conda available. Run these commands from the repository root.

```bash
conda create -n jigar python=3.11 pip -y
conda activate jigar
python install.py --gpu 0
```

Use a dedicated Python 3.11 environment for each checkout. You can choose a different environment name. The installer checks that `python` belongs to the active Conda environment and refuses to modify `base`. It installs the [pinned packages](../requirements.lock) with that interpreter's pip, verifies the [five source archives](../install/sources.json) and creates `configs/local.json` from the [template](../configs/machine.example.json) on first use. It registers local source paths in the environment's `jigar-sources.pth`. Rerun the installer if you move the checkout.

Keep the environment active for weight preparation and inference. Run `conda activate jigar` again in each new shell. All stages use the same interpreter by default. Set `--gpu` to an available device index to test CUDA, torchvision NMS, torch-scatter, torch-cluster and spconv. Omit it to check imports without exercising GPU kernels.

- The reference machine uses an RTX 4090 with 24 GiB of VRAM. Use a BF16-capable NVIDIA GPU and a driver compatible with the PyTorch 2.11.0 CUDA 12.8 binaries. The host also needs OpenGL, EGL and GLib runtime libraries. FLUX uses CPU offload and requires free system RAM.
- The Conda environment occupied about 8.7 GiB in our local installation. Model files used at inference total about 54 GB including the assembled U0. Allow additional space for the original DiT, update files, installation caches and temporary files.
- Package downloads use PyPI, PyTorch and PyG. Source archives come from GitHub. The installer checks SHA-256 before unpacking them. Rerun the command after an interrupted download. Existing source trees with a different revision are preserved. Back up local WiLoR files before moving a checkout.
- `python install.py --check --gpu 0` repeats the runtime checks without installing packages or loading checkpoints.
- `python -m pip install -e .` installs the lightweight controller only. Use the installer for inference. Download the model files separately.

### Offline installation

Prepare a Python 3.11 Conda environment with pip on the target machine. On a connected Linux x86-64 machine with the same Python version, run the following in a checkout of the same revision to collect the wheels.

```bash
python -m pip wheel -r requirements.lock -w .jigar/wheels \
  --find-links https://download.pytorch.org/whl/cu128/torch/ \
  --find-links https://download.pytorch.org/whl/cu128/torchvision/ \
  --find-links https://data.pyg.org/whl/torch-2.11.0+cu128.html
```

Copy `.jigar/wheels/` and the `.jigar/downloads/` source archives from an installed checkout to the same paths on the target machine. Activate the target environment and run `python install.py --offline`. Add `--gpu 0` for GPU checks. Model files are prepared separately.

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

Before downloading the [JIGAR weights](https://huggingface.co/jianiankarl/JIGAR), review the [weight terms](https://huggingface.co/jianiankarl/JIGAR/blob/main/LICENSE). You must comply with the [Hunyuan3D-2.1 territorial restrictions](../licenses/Hunyuan3D-2.1-LICENSE.txt) for U0 and JIG. The [weight guide](WEIGHTS.md) explains how to download and verify all three files in the default directory shown below.

```text
weights/jigar/
├── u0.safetensors
├── jig.safetensors
└── split.safetensors
```

Run the following command to verify the three files and assemble the model on CPU from your authorized DiT checkpoint.

```bash
python prepare_weights.py
```

The result uses about 12.23 GB under `.jigar/models/`. Use `--official` to specify an uncached DiT file. Use `--check` to verify a completed setup. The [weight guide](WEIGHTS.md) explains the file hashes, input paths and cache controls.

## 3. Check one image

If you have a matching image and replay file, verify the local paths without a VLM key. The repository includes neither file. Remove `--check` to run inference.

```bash
python infer.py --image demo/example.png --replay demo/response.json --check
```

For a new image, configure `vlm.model`, `vlm.base_url` and `vlm.api_key_env` in `configs/local.json` for an OpenAI-compatible vision service. The example model name comes from a previous run. Choose a model available to your account. Export the named credential in your shell and keep the secret out of JSON.

```bash
python infer.py --image photo.jpg --live-vlm --check
```

This preflight checks the image, local model paths, stage inputs and credential presence. It makes no API requests. Running with `--live-vlm` without `--check` sends the photograph and completion review images to your provider. See [inference and output](../README.md) for details.

## Maintaining the environment

Keep the [direct packages](../install/requirements.in) and [lockfile](../requirements.lock) in sync. The lock includes transitive dependencies. When changing PyTorch, update the matching torchvision and PyG builds and the wheel pages in [install.py](../install.py) and the offline instructions. Keep the lock free of remote URLs so offline installs use local wheels. Verify any new revisions in the [source manifest](../install/sources.json). Retest the GPU checks and one complete image after changing dependencies.
