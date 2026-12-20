"""Exercise the inference imports and optional GPU kernels without loading any weights."""

import argparse
import os
import warnings
from importlib import import_module
from pathlib import Path

from .infer import settings
from .interaction.jig.loading import ensure_vendor
from .vision.hand_pose.wilor import import_wilor_modules


def check_cuda():
    import spconv.pytorch as spconv
    import torch
    import torch_cluster
    import torch_scatter
    from torchvision.ops import nms

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and the selected GPU.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("JIGAR requires BF16 support on the selected GPU.")
    print(f"Testing {torch.cuda.get_device_name(0)} with CUDA {torch.version.cuda}", flush=True)
    with torch.no_grad():
        x = torch.arange(16, device="cuda", dtype=torch.float32).view(4, 4)
        group = torch.tensor([0, 0, 1, 1], device="cuda")
        total = torch_scatter.scatter_add(x[:, 0], group)
        sampled = torch_cluster.fps(x[:, :3].contiguous(), ratio=0.5, random_start=False)
        kept = nms(x, x[:, 0].contiguous(), 0.5)
        indices = torch.tensor(
            [[0, 1, 1, 1], [0, 1, 1, 2], [0, 1, 2, 1], [0, 1, 2, 2]], device="cuda", dtype=torch.int32
        )
        sparse = spconv.SparseConvTensor(x, indices, [4, 4, 4], 1)
        features = spconv.SubMConv3d(4, 4, 3, padding=1).cuda()(sparse).features
        if (
            total.tolist() != [4, 20]
            or len(sampled) != 2
            or len(kept) != 4
            or not torch.isfinite(features).all()
        ):
            raise RuntimeError("One or more CUDA extension checks failed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="False",
        PYOPENGL_PLATFORM="egl",
        TOKENIZERS_PARALLELISM="false",
    )
    if not args.cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        warnings.filterwarnings(
            "ignore", message="CUDA is not available or torch_xla is imported.*", category=UserWarning
        )
    warnings.filterwarnings("ignore", category=FutureWarning, module="(spconv|timm).*")
    cfg = settings(Path("configs/local.json"))
    ensure_vendor(cfg["hoi_reconstruct"]["hy3dshape_root"])

    import torch

    print(f"Checking PyTorch {torch.__version__} and model imports", flush=True)
    import sam3

    # Exercise lazy imports explicitly, including dependencies used only when unpickling models.
    for module in (
        "bitsandbytes",
        "chumpy",
        "dill",
        "openai",
        "safetensors.torch",
        "torch_cluster",
        "jigar.interaction.hoi_split.inference",
        "jigar.interaction.jig.vendor_hoi.render_denoiser",
        "jigar.vision.segmentation.processor",
    ):
        import_module(module)
    for module, symbol in (
        ("hy3dshape.models.autoencoders", "ShapeVAE"),
        ("hy3dshape.models.conditioner", "SingleImageEncoder"),
        ("diffusers", "AutoModel"),
        ("diffusers", "Flux2Pipeline"),
        ("transformers", "Mistral3ForConditionalGeneration"),
    ):
        getattr(import_module(module), symbol)

    if not (Path(sam3.__file__).resolve().parents[1] / "assets/bpe_simple_vocab_16e6.txt.gz").is_file():
        raise FileNotFoundError("SAM 3 tokenizer asset is missing.")
    import_wilor_modules(Path(cfg["wilor"]["repo"]))
    if args.cuda:
        check_cuda()
    print("Runtime ready. Prepare weights with prepare_weights.py, then run infer.py with --check.")


if __name__ == "__main__":
    main()
