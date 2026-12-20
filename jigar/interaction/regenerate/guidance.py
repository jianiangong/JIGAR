from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..jig.vendor_hoi.crop import crop_rgb
from ..jig.vendor_hoi.frame import CropTransform


def crop_from_frame(frame_npz: str | Path) -> CropTransform:
    fr = np.load(Path(frame_npz), allow_pickle=False)
    return CropTransform(
        anchor_uv=np.asarray(fr["palm_anchor_uv_orig"], np.float64),
        half_size_px=float(fr["crop_half_size_px"]),
        output_size=int(fr["output_size"]),
    )


def build_condition_image(
    object_rgba_path: str | Path, crop: CropTransform, *, original_size=None, alignment_meta=None
) -> np.ndarray:

    with Image.open(Path(object_rgba_path)) as im:
        if im.mode != "RGBA":
            raise ValueError("HOI reshape requires an RGBA foreground image")
        if alignment_meta is not None:
            from ...pipeline.io import read_json, sha

            meta = read_json(alignment_meta)
            if (
                original_size is None
                or list(original_size) != meta["source_image_size"]
                or list(im.size) != meta["canvas_size"]
            ):
                raise ValueError("Alignment canvas does not match original image")
            if sha(object_rgba_path) != meta["artifacts"]["object_rgba.png"]:
                raise ValueError("Aligned RGBA changed since alignment")
            transform = np.asarray(meta["original_to_canvas"], float)
            if (
                transform.shape != (3, 3)
                or not np.allclose(transform[:2, :2], np.eye(2))
                or not np.allclose(transform[2], [0, 0, 1])
            ):
                raise ValueError(
                    "Aligned canvas must use translation only relative to original pixel coordinates"
                )
            crop = CropTransform(
                anchor_uv=crop.anchor_uv + transform[:2, 2],
                half_size_px=crop.half_size_px,
                output_size=crop.output_size,
            )
        elif original_size is not None and im.size != tuple(original_size):
            raise ValueError(
                "HOI reshape requires original-size full-canvas RGBA, not a tight object crop"
            )
        rgba = np.asarray(im.convert("RGBA"))
    mask = rgba[..., 3] > 0
    if mask.sum() < 16:
        raise ValueError("Object mask has fewer than 16 pixels")
    canvas = np.full(rgba.shape[:2] + (3,), 255, np.uint8)
    canvas[mask] = rgba[mask][:, :3]
    out = np.asarray(crop_rgb(Image.fromarray(canvas, "RGB"), crop))
    if out.ndim == 3 and out.shape[-1] == 4:
        out = out[..., :3]
    if out.shape != (crop.output_size, crop.output_size, 3):
        raise RuntimeError("Unexpected size for the object guidance crop")
    return out.astype(np.uint8)


def image_stats(img518: np.ndarray, rgba_path: str | Path) -> dict:

    with Image.open(Path(rgba_path)) as im:
        a = np.asarray(im.convert("RGBA"))[..., 3] > 0
    white = (img518 >= 250).all(-1)
    return {
        "white_fraction": round(float(white.mean()), 4),
        "object_fraction_in_crop": round(float((~white).mean()), 4),
        "source_alpha_fraction": round(float(a.mean()), 5),
        "reference_train_white_fraction": 0.859,
    }
