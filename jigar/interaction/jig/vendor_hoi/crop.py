from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

from .frame import CropTransform


def _pil_affine_coefficients(crop: CropTransform) -> tuple[float, ...]:

    inverse = crop.output_pixels_to_orig
    return tuple(float(value) for value in inverse[:2].reshape(-1))


def crop_rgb(
    image: np.ndarray | Image.Image,
    crop: CropTransform,
    *,
    fill: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    pil = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    pil = pil.convert("RGB")
    output = pil.transform(
        (crop.output_size, crop.output_size),
        Image.Transform.AFFINE,
        _pil_affine_coefficients(crop),
        resample=Image.Resampling.BICUBIC,
        fillcolor=fill,
    )
    return np.asarray(output)


def crop_mask(mask: np.ndarray | Image.Image, crop: CropTransform) -> np.ndarray:
    pil = mask if isinstance(mask, Image.Image) else Image.fromarray(np.asarray(mask))
    pil = pil.convert("L")
    output = pil.transform(
        (crop.output_size, crop.output_size),
        Image.Transform.AFFINE,
        _pil_affine_coefficients(crop),
        resample=Image.Resampling.NEAREST,
        fillcolor=0,
    )
    return np.asarray(output)


def crop_rgb_and_masks(
    image: np.ndarray | Image.Image,
    masks: Sequence[np.ndarray | Image.Image],
    crop: CropTransform,
    *,
    image_fill: tuple[int, int, int] = (255, 255, 255),
) -> tuple[np.ndarray, list[np.ndarray]]:
    return crop_rgb(image, crop, fill=image_fill), [crop_mask(mask, crop) for mask in masks]
