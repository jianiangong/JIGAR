# Third-party materials

The [MIT License](LICENSE) covers original JIGAR source code. The upstream materials and adaptations identified below retain their own terms. The MIT grant excludes checkpoints, model updates, datasets, input images and rendered examples. The [Notice](Notice) accompanies this distribution.

## Code included in this repository

### Tencent Hunyuan3D-2.1

The denoiser extensions in `jigar/interaction/jig/vendor_hoi/` build on [HunYuanDiTPlain](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/82920d643c0dc2f7bfd7255f45f62d386edfe60c/hy3dshape/hy3dshape/models/denoisers/hunyuandit.py). The original file credits Tencent for its 2024 modifications. The JIGAR authors made the following changes.

- `mirror_denoiser.py` adds hand conditioning, attention biases and feed-forward adapters.
- `render_denoiser.py` combines image and hand-render tokens and adds low-rank updates to the denoiser.

The [Tencent Hunyuan 3D 2.1 Community License Agreement](licenses/Hunyuan3D-2.1-LICENSE.txt) governs covered portions and derivatives. Sections 5(a) and 5(b), including the Acceptable Use Policy in Exhibit A, are incorporated into the terms for those materials. Their use and redistribution must comply with those sections. In particular, the agreement restricts using covered works, outputs or results to improve other AI models, with an exception for Hunyuan3D-2.1 and its model derivatives.

The licensed territory excludes the **European Union, the United Kingdom and South Korea**. Section 5(c) also restricts the use, reproduction, modification, distribution and display of outputs and results outside that territory. Section 3 specifies the agreement, notices, modification statements and disclosures required for distribution. See the [required notice](Notice), [Tencent’s additional third-party notices](licenses/Hunyuan3D-2.1-NOTICE.txt) and [current upstream agreement](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE).

### SAM 3

`jigar/vision/segmentation/processor.py` adapts Meta’s [Sam3Processor](https://github.com/facebookresearch/sam3/blob/2d1cbaeac7b52ca64baf61e58973d0940ae843d0/sam3/model/sam3_image_processor.py). The JIGAR authors changed mask processing to resize in chunks and retain binary masks on the CPU. The [SAM License](licenses/SAM3-LICENSE.txt) governs this adaptation. Retain the agreement with redistributed SAM materials and derivatives, and acknowledge SAM in publications using those materials.

### WiLoR and hand detection

The camera-coordinate conversion and overlay in `jigar/vision/hand_pose/wilor.py` follow the [WiLoR demo](https://github.com/rolpotamias/WiLoR/blob/819369a764905a26a4e80aae04bbfa9c7e4f6512/demo.py) by Potamias et al. JIGAR adds hand selection and exports camera and MANO parameters. The MIT grant excludes upstream material in this integration.

[WiLoR’s authors](https://github.com/rolpotamias/WiLoR#license) specify [CC BY-NC-ND 4.0](licenses/WiLoR-LICENSE.txt) for their models. The license permits non-commercial sharing with attribution and prohibits sharing adapted material under that license. Any necessary permission to share adapted WiLoR material must come from the rights holder.

The same hand-pose module directly imports Ultralytics YOLO for detection. Version [8.3.228](https://github.com/ultralytics/ultralytics/tree/v8.3.228) is distributed under [AGPL-3.0](licenses/Ultralytics-AGPL-3.0.txt). Review [Ultralytics’ licensing options](https://www.ultralytics.com/license) and the obligations applicable to your integration, including source availability where required. The JIGAR MIT grant does not override those obligations.

### Point Transformer V3

The split classifier includes an adapted [Point Transformer V3](https://github.com/Pointcept/Pointcept/tree/main/pointcept/models/point_transformer_v3) and [serialization utilities](https://github.com/Pointcept/Pointcept/tree/main/pointcept/models/utils/serialization). Keep the [bundled MIT license and copyright notices](jigar/interaction/hoi_split/vendor/point_transformer_v3/LICENSE) with this code.

- Xiaoyang Wu and Kaixin Xu adapted the Hilbert implementation from [PrincetonLIPS/numpy-hilbert-curve](https://github.com/PrincetonLIPS/numpy-hilbert-curve).
- The [Z-order implementation](https://github.com/Pointcept/Pointcept/blob/main/pointcept/models/utils/serialization/z_order.py) credits Peng-Shuai Wang.

## Resources obtained during setup

The installer retrieves the five source repositories pinned in `install/sources.json` into `external/`. It also installs dependencies from `requirements.lock`. The following table identifies the principal external components. Each dependency retains its own license. Obtain checkpoints directly from the providers under the terms you accept there.

| Component | Source, access and terms |
| --- | --- |
| 3D backbone and ShapeVAE | [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) and [official checkpoints](https://huggingface.co/tencent/Hunyuan3D-2.1). The territory and use restrictions above apply. |
| Image segmentation | [SAM 3](https://github.com/facebookresearch/sam3) and [checkpoint access](https://huggingface.co/facebook/sam3). Review the [SAM License](licenses/SAM3-LICENSE.txt). |
| Hand pose | [WiLoR](https://github.com/rolpotamias/WiLoR) and [model and detector files](https://huggingface.co/spaces/rolpotamias/WiLoR/tree/main/pretrained_models). Observe the WiLoR and detector terms above. |
| Hand geometry | Register for [MANO](https://mano.is.tue.mpg.de/) and keep `MANO_RIGHT.pkl` local. Review the [MANO research license](https://mano.is.tue.mpg.de/license.html) and [SMPL-X software terms](https://github.com/vchoutas/smplx/blob/main/LICENSE). |
| Image completion | [FLUX.2-dev 4-bit](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit) derives from [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev). Review the [non-commercial license](https://huggingface.co/black-forest-labs/FLUX.2-dev/blob/main/LICENSE.md), including its limits on production use and its content filtering or review conditions. |
| Image features | [DINOv2-large](https://huggingface.co/facebook/dinov2-large) is released under [Apache-2.0](licenses/Apache-2.0.txt). |
| Runtime libraries | [Diffusers](https://github.com/huggingface/diffusers/blob/25b85c1d0b18adf0271fb9f4b547aea244a889ca/LICENSE) and [EVA Decord](https://github.com/georgia-tech-db/eva-decord/blob/master/LICENSE) use Apache-2.0. [Chumpy](https://github.com/mattloper/chumpy/blob/580566eafc9ac68b2614b64d6f7aaa84eebb70da/LICENSE.txt) uses MIT. [PyMeshLab](https://pypi.org/project/pymeshlab/2022.2.post3/) uses the GPL. |

## Project weights and visual material

The U0 and JIG updates adapt Hunyuan3D-2.1 and are subject to the territorial restrictions above. The split classifier is a separate JIGAR model. The [JIGAR weight terms](https://huggingface.co/jianiankarl/JIGAR/blob/main/LICENSE) allow direct download of the published files for non-commercial research without individual approval. Upstream models remain subject to their providers’ terms.

The research uses [ObMan](https://www.di.ens.fr/willow/research/obman/data/license.html), [ShapeNet](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) and MANO. The paper also describes a refinement stage using [DexYCB](https://dex-ycb.github.io/). The source archive includes no training or evaluation dataset, ground truth, model checkpoint or saved service response.

The README figure shows AI-generated reconstructions rendered by the JIGAR authors from selected examples in [SHOWMe](https://github.com/naver/showme/blob/main/DATASET_README.md#license), [HOT3D](https://huggingface.co/datasets/bop-benchmark/hot3d/blob/main/hot3d_dataset_license_agreement.pdf) and [HO-Cap](https://irvlutd.github.io/HOCap/). See the respective dataset terms for the input material. The authors maintain the interactive gallery separately.

## Vision-language service

Live inference sends the input photograph and completion-review images to the configured provider. Use images you have permission to transmit. Check the provider’s data processing and output terms. The completion check evaluates object consistency. Users remain responsible for any content filtering or legal review required before transmission or sharing.
