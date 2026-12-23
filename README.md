<h1 align="center">JIGAR</h1>

<p align="center">
  <strong>Intrinsic Alignment by Generation:<br>
  Monocular Hand–Object Reconstruction via Interaction Scaffolds</strong><br>
  <strong>Accepted at ICLR 2027</strong>
</p>

<p align="center">
  Jianian Gong<sup>1</sup>, Ziyi Wang<sup>1</sup>, Xinshun Wang<sup>1</sup>, Tianming Xu<sup>1</sup>,<br>
  Bin Ren<sup>2,5</sup>, Jingcai Guo<sup>3</sup>, Salman Khan<sup>2</sup>, Nicu Sebe<sup>4</sup>, Mengyuan Liu<sup>1†</sup>
</p>

<p align="center">
  <sup>1</sup>State Key Laboratory of General Artificial Intelligence, Peking University, Shenzhen Graduate School<br>
  <sup>2</sup>Mohamed bin Zayed University of Artificial Intelligence &nbsp; <sup>3</sup>Hong Kong Polytechnic University<br>
  <sup>4</sup>University of Trento &nbsp; <sup>5</sup>École Polytechnique Fédérale de Lausanne<br>
  <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://jianiangong.github.io/JIGAR/">Project Page</a> &nbsp;·&nbsp;
  <a href="https://jianiangong.github.io/JIGAR/#interactive">Interactive Gallery</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/jianiankarl/JIGAR">Weights</a> &nbsp;·&nbsp;
  <a href="#paper-results">Paper results</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a> &nbsp;·&nbsp;
  <a href="#license">License</a>
</p>

![Six JIGAR reconstructions showing hands holding a ring, hammer, small container, spatula, flat rectangular object and bottle](assets/jigar.png)

<p align="center"><em>AI-generated 3D reconstructions. Hands are blue and objects are orange. From left to right, two examples each from SHOWMe, HOT3D and HO-Cap.</em></p>

**JIGAR (Joint Interaction Generation and Asset Recovery)** reconstructs a hand and the object it holds from one RGB photo. The output is a pair of separate 3D meshes that share a camera frame and preserve the estimated grasp.

This release covers **single-image inference**. Training data, training code and benchmark scripts are excluded. The three [JIGAR weights](https://huggingface.co/jianiankarl/JIGAR) are available for direct download for non-commercial research. No login or application is required. See the [weight guide](docs/WEIGHTS.md) for instructions and checksums.

## How it works

1. **Joint Interaction Generation.** The photo and two views of the estimated hand guide a 3D generator. It produces an *interaction scaffold*, a joint mesh that captures the relative pose and scale of the hand and object.
2. **Asset Recovery.** JIGAR splits the scaffold, regenerates the object in place using an inpainted view, and retains the parametric hand from WiLoR. Hand-only registration brings the object into the WiLoR frame without optimizing the relative placement of the hand and object at test time.

If the vision model rejects the inpainted view or marks it uncertain, JIGAR keeps the object surface from the split scaffold.

## Quick start

Use a clear photo of **one right hand holding one object**. You only need the RGB image as input.

### 1. Set up Conda

Start in the repository root on Linux x86-64 with Conda and a BF16-capable NVIDIA GPU. Our reference GPU was a 24 GiB RTX 4090. Review the [third-party terms](THIRD_PARTY.md) before installation, including the Hunyuan3D-2.1 territory restrictions.

```bash
conda create -n jigar python=3.11 pip -y
conda activate jigar
python install.py --gpu 0
```

The installer uses pip in the active environment to install PyTorch 2.11.0 for CUDA 12.8 and the other pinned dependencies. It also prepares the upstream source trees and creates `configs/local.json`. In a new shell, run `conda activate jigar` before continuing. See [Setup](docs/SETUP.md) for system requirements, offline installation and checks.

### 2. Prepare the models

Obtain [the upstream models](docs/SETUP.md) from their providers, including Hunyuan3D-2.1, DINOv2, SAM 3, FLUX, WiLoR and MANO. The installer leaves model downloads to you.

**Before downloading**, make sure you comply with the [Hunyuan3D-2.1 license](licenses/Hunyuan3D-2.1-LICENSE.txt). Its licensed territory excludes the **European Union, the United Kingdom and South Korea**. These restrictions apply to U0 and JIG, including when you download the full bundle.

Follow the [download and verification steps](docs/WEIGHTS.md) to place the two JIGAR updates and the split model in `weights/jigar/` (376.23 MB total). Prepare the local model once.

```bash
python prepare_weights.py
```

Preparation verifies the files and builds a 12.23 GB local model on CPU. If the official DiT checkpoint is outside the model cache, add `--official /path/to/model.fp16.ckpt`. Repeat runs reuse the verified model.

### 3. Reconstruct one image

Choose an OpenAI-compatible vision model and endpoint in `configs/local.json`. Export the API key using the environment variable named by `vlm.api_key_env`. The [configuration template](configs/machine.example.json) uses `DASHSCOPE_API_KEY`.

**Image privacy.** The first command checks local files and the presence of the API key without sending anything. The second sends the photo and completion review images to your provider. Use images you have permission to send. API charges may apply.

```bash
python infer.py --image photo.jpg --live-vlm --check
python infer.py --image photo.jpg --live-vlm --gpu 0 --out outputs/cup
```

Use a new output directory for each run. Add `--keep-work` to retain intermediate files and logs for debugging. These can contain private images and service responses.

<details>
<summary>Replay a recorded example without an API key</summary>

Use this command with an image and its matching replay file.

```bash
python infer.py --image demo/example.png --replay demo/response.json --out outputs/replay
```

Replay supplies the two recorded vision-model decisions. All local model stages still run. The input and both review images must match the recorded checksums. A mismatch stops the run without contacting a live service. The source package includes no input photos or replay records.

</details>

## Outputs

| File | Contents |
| --- | --- |
| `outputs/cup/hand.ply` | Recovered hand mesh with MANO topology |
| `outputs/cup/object.ply` | Regenerated or directly split object mesh |
| `outputs/cup/metadata.json` | Coordinate frame, units, object source, vision-model mode and file checksums |

Import both PLY files into the same scene **without recentering or rescaling them individually**. Coordinates are in metres in the WiLoR camera frame. X points right, Y up and Z toward the viewer.

Single-view reconstruction can miss hidden details. Errors in hand pose, segmentation or image completion can affect the final geometry. Contact is not guaranteed to be free of interpenetration.

To run the offline unit tests, use `python -m unittest discover -s tests`.

## Paper results

The paper evaluates 500 RGB frames per dataset. The table reports JIGAR on the subset of each dataset where all seven methods produced valid outputs. The six examples above are selected qualitative results. The inference bundle predates the DexYCB refinement described in the paper. The scores below have not been verified for this bundle.

| Dataset | Shared valid frames | CD<sub>h</sub> ↓ (mm) | F@5<sub>h</sub> ↑ | F@10<sub>h</sub> ↑ |
| --- | ---: | ---: | ---: | ---: |
| SHOWMe | 457 | 21.06 | 0.422 | 0.665 |
| HOT3D | 375 | 27.39 | 0.352 | 0.582 |
| HO-Cap | 317 | 29.83 | 0.314 | 0.523 |

After scale normalization, we rigidly align the predicted hand with the reference hand and apply the same transform to the object. The scores therefore reflect both object shape and placement relative to the hand. CD is symmetric Chamfer distance (L1). The F-scores use surface-distance thresholds of 5 and 10 mm.

### Interactive 3D gallery

The [interactive gallery](https://jianiangong.github.io/JIGAR/#interactive) pairs each input photo with its 3D reconstruction. Explore 30 examples each from SHOWMe, HOT3D and HO-Cap in your browser. Drag to rotate, click the model to enable scroll zoom, or toggle the hand and object separately. No installation is required.

## Citation

JIGAR has been accepted at ICLR 2027. We will add the arXiv link and BibTeX entry when the preprint is available.

## License

The [MIT License](LICENSE) covers the authors’ original JIGAR source code. The [JIGAR weight terms](https://huggingface.co/jianiankarl/JIGAR/blob/main/LICENSE) cover the project weights for non-commercial research. [Third-party materials](THIRD_PARTY.md) and the [Notice](Notice) identify components and adaptations governed by their own terms. Datasets and visual assets are outside the MIT grant.

The [Hunyuan3D-2.1 agreement](licenses/Hunyuan3D-2.1-LICENSE.txt) excludes the European Union, the United Kingdom and South Korea from its licensed territory. Section 5(c) also covers outputs and results. Several required models have non-commercial terms. See the [weight guide](docs/WEIGHTS.md) for access requirements.

## Acknowledgements

We thank the teams behind Hunyuan3D-2.1, Point Transformer V3, SAM 3, FLUX.2, DINOv2, WiLoR, MANO and Ultralytics, and the creators of the datasets used in our research.
