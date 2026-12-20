from __future__ import annotations

from pathlib import Path

from ...pipeline.io import sha


def load_model(cfg, items):
    return None


def _read(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.getchannel("A") if im.mode == "RGBA" else im.convert("L"))


def run_case(model, case, cfg, *, stage=None):
    import numpy as np
    from PIL import Image
    from . import recipes

    c = dict(cfg.get("hoi_preprocess", {}))
    recipe = str(c.get("recipe", "none"))
    root = Path(case["root"])
    seg = root / "hoi_segment" / "original"
    image_path = Path(case["image"])
    with Image.open(image_path) as im:
        rgba = np.asarray(im.convert("RGBA"))
    rgb = rgba[..., :3]
    from ...pipeline.sources import original_masks, case_path

    paths = original_masks(case)
    if paths == [image_path]:
        alpha = rgba[..., 3] > 0
        if not alpha.any() or alpha.all():
            raise ValueError(
                "Source image must have a nonempty, nonfull alpha channel when no masks are provided"
            )
    elif len(paths) == 1:
        alpha = _read(paths[0]) > 127
    else:
        alpha = recipes.union_alpha(_read(paths[0]), _read(paths[1]), None)
    if alpha.shape != rgb.shape[:2] or not alpha.any():
        raise ValueError("HOI alpha must be nonempty and match original image size")
    alpha_from = " | ".join(map(str, paths))
    kw = {}
    if recipe == "up_v7aa":
        m2 = c.get("mask_2x_path")
        if m2:
            kw["mask_2x"] = _read(case_path(m2, case))
        if c.get("roi_xywh"):
            kw["roi"] = tuple(int(v) for v in c["roi_xywh"])
    result = recipes.run_recipe(recipe, rgb, alpha, **kw)
    out = root / "hoi_prep"
    meta = recipes.write_outputs(
        out,
        result,
        {
            "recipe": recipe,
            "source_image": str(image_path),
            "source_image_sha256": sha(image_path),
            "alpha_from": alpha_from,
            "image_size_wh": [int(rgb.shape[1]), int(rgb.shape[0])],
            "clean_info": result.get("clean_info"),
        },
    )
    return meta
