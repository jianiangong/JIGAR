# Project weights

The full single-image pipeline requires **all three files** below. The [JIGAR weight terms](https://huggingface.co/jianiankarl/JIGAR/blob/main/LICENSE) permit non-commercial research. The [MIT License](../LICENSE) covers original source code only. The source installer never downloads weights, accepts terms or contacts an image service.

| File inside `weights/jigar/` | Size | Purpose |
| --- | ---: | --- |
| `u0.safetensors` | 176.38 MB | 336 LoRA matrices and 84 feed-forward adapter tensors for the 3D backbone |
| `jig.safetensors` | 182.70 MB | 475 trained tensors for joint reconstruction |
| `split.safetensors` | 17.15 MB | Complete hand and object surface classifier with 213 tensors, including four counters |

These three files total 376,231,240 bytes. They contain no upstream DiT checkpoint, optimizer state, training configuration, MANO files, inputs or saved predictions. The surface classifier is an independent project model. It has no public base checkpoint to which a user could apply a delta.

The bundle contains the synthetic-training version of JIGAR, before DexYCB refinement. The JIG checkpoint corresponds to the end of the seven-epoch render-conditioned stage.

## Weight licenses

**U0 and JIG.** These updates adapt Tencent Hunyuan3D-2.1. The [community agreement](../licenses/Hunyuan3D-2.1-LICENSE.txt) restricts distribution and use to its licensed territory, which excludes the **European Union, the United Kingdom and South Korea**. Follow its acceptable use and redistribution provisions and the [Notice](../Notice). Obtain the official DiT and ShapeVAE directly from the provider. Keep the locally assembled checkpoint private.

**Split.** The JIGAR weight terms also cover this independently trained classifier. The [Point Transformer V3 code license](../jigar/interaction/hoi_split/vendor/point_transformer_v3/LICENSE) covers the included implementation.

See [Third-party materials](../THIRD_PARTY.md) for upstream licenses and dataset credits.

## Download from Hugging Face

You can download the [JIGAR weights](https://huggingface.co/jianiankarl/JIGAR) directly without a login, application or individual approval. Third-party models retain their own [access requirements](SETUP.md).

Run these commands from the repository root after `conda activate jigar`. The [installer](SETUP.md) provides the Hugging Face CLI. The download includes the three files, checksums, terms and notices.

> **Download restrictions.** You must comply with the [Hunyuan3D-2.1 license](../licenses/Hunyuan3D-2.1-LICENSE.txt) when downloading or using U0 and JIG. Its licensed territory excludes the **European Union, the United Kingdom and South Korea**. The command below downloads both updates as part of the full bundle.

```bash
hf download jianiankarl/JIGAR --local-dir weights/jigar
(cd weights/jigar && sha256sum -c ../../docs/weights.sha256)
```

Check that each line ends in `OK`. The expected hashes come from this [source release](weights.sha256). If a file is missing or the digest differs, check that your code and weights belong to the same release before proceeding.

### Already have the files?

Place existing local copies directly in `weights/jigar/`. If you received the two original ZIP archives, extract both from the source root instead. They already include the directory structure.

```bash
unzip /path/to/JIGAR-updates.zip
unzip /path/to/JIGAR-split.zip
(cd weights/jigar && sha256sum -c ../../docs/weights.sha256)
```

## Build the local model

Complete the [environment and external model setup](SETUP.md). Obtain the authorized [Hunyuan3D-2.1 DiT](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/main/hunyuan3d-dit-v2-1) file `hunyuan3d-dit-v2-1/model.fp16.ckpt`. The ShapeVAE is a separate inference dependency.

Run the preparation script once. Allow at least 12.23 GB of additional disk space for the cache. A reference CPU build peaked at 19.3 GiB of process memory. Leave additional memory for the system and inference.

```bash
python prepare_weights.py
```

The script first looks for the DiT in the configured Hugging Face cache. It then checks `$HY3DGEN_MODELS/tencent/Hunyuan3D-2.1/`, using `~/.cache/hy3dgen` as the default model root. Use an explicit path if the file is elsewhere.

```bash
python prepare_weights.py --official /path/to/hunyuan3d-dit-v2-1/model.fp16.ckpt
```

You can set `official_dit`, `weights` and `u0_cache` in `configs/local.json`. Paths in this file are relative to the directory containing it. Use the same `--config` with preparation and inference. The optional `--weights` flag overrides input locations for preparation only. Keep the cache outside the project weight folder.

## Verify an installation

```bash
python prepare_weights.py --check
```

The [manifest](../jigar/weights.json) records the expected official and project SHA-256 digests and the required model settings. A [checksum list](weights.sha256) is also available. Preparation verifies all project files before reading any checkpoint. On first use it verifies the official DiT, builds the local model on CPU and stores it with a checksum receipt under `.jigar/models/`. A repeat run validates and reuses that cache. The check command never builds a model or requests a download. If validation fails, check the indicated file. Move a damaged cache directory aside before rebuilding.

The script converts the original 752 DiT tensors to FP32. For each of 168 attention projections it adds `B @ A` in FP32. Training used a LoRA scale of one. The remaining 584 tensors keep their original values. The script also places 84 adapter tensors into the appropriate feed-forward layers. Joint reconstruction loads the JIG update on top of this 836-tensor model. Object regeneration uses the earlier adapter state, so both sets of adapters are required.

Keep the assembled model and receipt local. See the [upstream terms](../THIRD_PARTY.md) before any redistribution.
