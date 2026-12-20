from __future__ import annotations
import os
from pathlib import Path
from ...pipeline.io import write_json, sha
from ...pipeline.validation import validate_mask


def load_model(cfg, items):
    c = cfg["inpaint"]
    cache = Path(c["hf_home"])
    os.environ.update(
        HF_HOME=str(cache),
        HF_HUB_CACHE=str(cache / "hub"),
        HUGGINGFACE_HUB_CACHE=str(cache / "hub"),
        TRANSFORMERS_CACHE=str(cache / "transformers"),
        HF_HUB_OFFLINE="1",
    )
    from . import flux2
    import torch

    flux2.MODEL_ID = c["model"]
    flux2.NUM_INFERENCE_STEPS = c["steps"]
    return flux2.load_flux2_pipeline(torch.bfloat16, device="cuda:0", cpu_offload=c["cpu_offload"])


def run_case(model, case, cfg, *, stage=None):
    from PIL import Image
    from . import flux2

    root = Path(case["root"])
    c = cfg["inpaint"]
    size = Image.open(case["image"]).size
    for name in ["hand", "object"]:
        validate_mask(root / f"hoi_segment/original/{name}_mask.png", size)
    result = flux2.process_image(
        pipe=model,
        image_path=Path(case["image"]),
        output_root=root.parent,
        seed=c["seed"],
        output_subdir="inpaint",
        guidance_scale=c["guidance_scale"],
        device="cuda:0",
        crop_roi=c["crop_roi"],
        full_image_mode=c["full_image_mode"],
        full_model_size=c["full_model_size"],
        roi_target_area_fraction=c["roi_target_area_fraction"],
        description_strategy=c.get("description_strategy", "recommended"),
        background_blur=c.get("background_blur", "progressive_seam"),
    )

    if Image.open(result).size != size:
        raise ValueError("Unexpected FLUX output size")
    import numpy as np

    original = np.array(Image.open(case["image"]).convert("RGB"))
    composite = np.array(Image.open(root / f"inpaint/{case['id']}_inpainted_object.png").convert("RGB"))
    legal = np.array(Image.open(root / "inpaint/legal_edit_mask.png").convert("L")) > 0
    changed = np.any(original != composite, axis=-1)
    outside = int((changed & ~legal).sum())
    if outside:
        raise ValueError("Composite modified pixels outside legal edit mask")
    write_json(
        root / "inpaint/validation.json",
        dict(
            composite_changed_outside_mask=outside,
            reconstruction_source=str(result),
            raw_full_sha256=sha(result),
            vlm_sha256=sha(root / "VLM_description.json"),
            drift_correction=False,
        ),
    )
