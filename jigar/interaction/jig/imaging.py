from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .vendor_hoi.crop import crop_rgb
from .vendor_hoi.frame import CropTransform

SOFT_BAND = 0.02


def composite_white(image_rgb: np.ndarray, alpha: np.ndarray) -> Image.Image:
    rgb = np.asarray(image_rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an RGB image with shape H x W x 3 and dtype uint8")
    a = np.asarray(alpha)
    if a.shape != rgb.shape[:2]:
        raise ValueError("Alpha and RGB must have the same spatial resolution")
    if a.dtype == np.uint8:
        rgba = np.dstack([rgb, a])
        canvas = Image.new("RGBA", (rgb.shape[1], rgb.shape[0]), (255, 255, 255, 255))
        return Image.alpha_composite(canvas, Image.fromarray(rgba, "RGBA")).convert("RGB")
    if a.min() < 0 or a.max() > 1:
        raise ValueError("Alpha values must be in [0, 1]")
    canvas = np.full_like(rgb, 255)
    band = a > SOFT_BAND

    a3 = a[..., None]
    blend = np.clip(rgb * a3 + 255.0 * (1.0 - a3), 0, 255).astype(np.uint8)
    canvas[band] = blend[band]
    return Image.fromarray(canvas, "RGB")


def crop_for_model(composited: Image.Image, crop: CropTransform, scale: float) -> np.ndarray:

    c = (
        crop
        if scale == 1
        else CropTransform(
            anchor_uv=crop.anchor_uv * scale,
            half_size_px=float(crop.half_size_px) * scale,
            output_size=int(crop.output_size),
        )
    )
    out = np.asarray(crop_rgb(composited, c))
    if out.shape != (crop.output_size, crop.output_size, 3):
        raise RuntimeError("The RGB crop has an unexpected output size")
    return out


def load_prep(prep_dir: str | Path) -> tuple[np.ndarray, np.ndarray, float]:

    prep_dir = Path(prep_dir)
    import json

    meta = json.loads((prep_dir / "meta.json").read_text(encoding="utf-8"))
    with Image.open(prep_dir / "image_s.png") as im:
        rgb = np.asarray(im.convert("RGB"))
    if meta["alpha_soft"]:
        alpha = np.load(prep_dir / "alpha_s.npy", allow_pickle=False)
    else:
        with Image.open(prep_dir / "alpha_s.png") as im:
            alpha = np.asarray(im.convert("L"))
    if alpha.shape != rgb.shape[:2] or not np.isfinite(alpha).all():
        raise ValueError("Preprocessed alpha must be finite and match image_s size")
    return rgb, alpha, float(meta["scale"])
