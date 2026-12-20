from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

PAD = 3
BLOB_MIN_PX = 100
ANTIALIAS = 0.7
GRABCUT_SEED = 20260819


def roi_from_alpha(alpha: np.ndarray, pad: int = PAD) -> tuple[int, int, int, int]:

    h, w = alpha.shape[:2]
    ys, xs = np.nonzero(alpha > 0)
    if len(xs) == 0:
        raise ValueError("Cannot crop an empty mask")
    x0 = max(int(xs.min()) - pad, 0)
    y0 = max(int(ys.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad, w - 1)
    y1 = min(int(ys.max()) + pad, h - 1)
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def recipe_none(rgb: np.ndarray, alpha: np.ndarray) -> dict:
    a = (np.asarray(alpha) > 0).astype(np.uint8) * 255
    return {
        "image": np.asarray(rgb, np.uint8),
        "alpha_hard": a,
        "alpha_soft": None,
        "scale": 1,
        "roi": None,
    }


def recipe_up_v7aa(
    rgb: np.ndarray,
    alpha: np.ndarray,
    *,
    mask_2x: np.ndarray | None = None,
    roi: tuple[int, int, int, int] | None = None,
    scale: int = 2,
) -> dict:
    from scipy.ndimage import label as _label
    from . import clean_bg_leak as CB

    rgb = np.asarray(rgb, np.uint8)
    a_full = np.asarray(alpha) > 0
    h, w = rgb.shape[:2]
    x0, y0, roi_w, roi_h = roi if roi is not None else roi_from_alpha(a_full)
    canvas = np.full((h * scale, w * scale, 3), 255, np.uint8)
    sr_rgb = np.asarray(
        Image.fromarray(rgb[y0 : y0 + roi_h, x0 : x0 + roi_w]).resize(
            (roi_w * scale, roi_h * scale), Image.Resampling.BICUBIC
        )
    )
    if mask_2x is None:
        mask_sr = (
            np.asarray(
                Image.fromarray(
                    (a_full[y0 : y0 + roi_h, x0 : x0 + roi_w] * 255).astype(np.uint8)
                ).resize((roi_w * scale, roi_h * scale), Image.Resampling.NEAREST)
            )
            > 127
        )
    else:
        mask_sr = np.asarray(mask_2x) > 0
        if mask_sr.shape != sr_rgb.shape[:2]:
            raise ValueError(
                f"Mask dimensions {mask_sr.shape} differ from the upsampled crop {sr_rgb.shape[:2]}"
            )
    target = canvas[y0 * scale : y0 * scale + sr_rgb.shape[0], x0 * scale : x0 * scale + sr_rgb.shape[1]]
    if target.shape[:2] != sr_rgb.shape[:2]:
        raise RuntimeError(f"Expected a crop of size {sr_rgb.shape[:2]}, got {target.shape[:2]}")

    a_roi = a_full[y0 : y0 + roi_h, x0 : x0 + roi_w]
    s_roi = (
        np.asarray(
            Image.fromarray((mask_sr * 255).astype(np.uint8)).resize(
                (roi_w, roi_h), Image.Resampling.NEAREST
            )
        )
        > 127
    )
    lab, n = _label(a_roi & ~s_roi)
    if n:
        ar = np.bincount(lab.ravel())
        add = np.isin(lab, [i for i in range(1, len(ar)) if ar[i] >= BLOB_MIN_PX])
        mask_sr = mask_sr | (
            np.asarray(
                Image.fromarray(((s_roi | add) * 255).astype(np.uint8)).resize(
                    (mask_sr.shape[1], mask_sr.shape[0]), Image.Resampling.NEAREST
                )
            )
            > 127
        )
    mk, info = CB.clean_v6(sr_rgb, mask_sr, scale, antialias=ANTIALIAS, dilate_px=0.0)
    if "alpha" not in info:
        raise RuntimeError("The cleanup step did not produce an alpha channel. Enable antialiasing.")

    a_roi_soft = np.asarray(info["alpha"])
    alpha_soft = np.zeros((h * scale, w * scale), a_roi_soft.dtype)
    alpha_soft[y0 * scale : y0 * scale + sr_rgb.shape[0], x0 * scale : x0 * scale + sr_rgb.shape[1]] = (
        a_roi_soft
    )
    target[...] = sr_rgb
    return {
        "image": canvas,
        "alpha_hard": None,
        "alpha_soft": alpha_soft,
        "scale": scale,
        "roi": [int(x0), int(y0), int(roi_w), int(roi_h)],
        "clean_info": {k: v for k, v in info.items() if k not in ("alpha", "out")},
    }


def run_recipe(recipe: str, rgb: np.ndarray, alpha: np.ndarray, **kw) -> dict:
    if recipe == "none":
        return recipe_none(rgb, alpha)
    if recipe == "up_v7aa":
        return recipe_up_v7aa(rgb, alpha, **kw)
    raise ValueError(f"Unknown preprocessing recipe {recipe!r}. Choose none or up_v7aa.")


def union_alpha(
    hand_mask: np.ndarray | None, object_mask: np.ndarray | None, alpha: np.ndarray | None
) -> np.ndarray:
    if alpha is not None:
        return np.asarray(alpha) > 0
    if hand_mask is None or object_mask is None:
        raise ValueError("Computing the alpha channel requires hand_mask and object_mask")
    return (np.asarray(hand_mask) > 127) | (np.asarray(object_mask) > 127)


def write_outputs(out_dir: str | Path, result: dict, meta_extra: dict) -> dict:
    import json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result["image"], "RGB").save(out / "image_s.png")
    if result["alpha_soft"] is not None:
        np.save(out / "alpha_s.npy", result["alpha_soft"])
        Image.fromarray(
            np.clip(np.round(result["alpha_soft"] * 255), 0, 255).astype(np.uint8), "L"
        ).save(out / "alpha_s.png")
        soft = True
    else:
        (out / "alpha_s.npy").unlink(missing_ok=True)
        Image.fromarray(result["alpha_hard"], "L").save(out / "alpha_s.png")
        soft = False
    meta = {
        "scale": result["scale"],
        "roi_xywh": result["roi"],
        "alpha_soft": soft,
        "pad": PAD,
        "antialias": ANTIALIAS if soft else 0.0,
        "grabcut_seed": GRABCUT_SEED if soft else None,
        "band_threshold": 0.02 if soft else None,
        **meta_extra,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta
