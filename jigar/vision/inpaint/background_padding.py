import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, binary_erosion


def fill_background(reference, valid, foreground, *, sigma_at_512=16, guard_at_512=6):
    rgb = np.asarray(reference.convert("RGB"))
    valid = np.asarray(valid, bool)
    foreground = np.asarray(foreground, bool)
    if valid.shape != rgb.shape[:2] or foreground.shape != valid.shape:
        raise ValueError("Mask/image shape mismatch")
    scale = max(reference.size) / 512

    protected = (
        distance_transform_edt(~foreground) <= guard_at_512 * scale if foreground.any() else foreground
    )
    donors = (
        binary_erosion(valid, iterations=max(1, int(np.ceil(2 * scale))), border_value=0) & ~protected
    )
    out = rgb.copy()
    fallback = not donors.any()
    if not valid.all():
        if fallback:
            background = np.full_like(rgb, 127)
        else:
            _, indices = distance_transform_edt(~donors, return_indices=True)
            nearest = rgb[tuple(indices)]
            background = (
                np.rint(
                    gaussian_filter(
                        nearest.astype(np.float32),
                        sigma=(sigma_at_512 * scale, sigma_at_512 * scale, 0),
                        mode="reflect",
                    )
                )
                .clip(0, 255)
                .astype(np.uint8)
            )
        out[~valid] = background[~valid]
    assert np.array_equal(out[valid], rgb[valid])
    return Image.fromarray(out), dict(
        padding_policy="background_only_nearest_then_smooth",
        foreground_guard_model_px=guard_at_512 * scale,
        smoothing_sigma_model_px=sigma_at_512 * scale,
        background_donor_pixels=int(donors.sum()),
        padding_model_pixels=int((~valid).sum()),
        neutral_fallback=bool(fallback and not valid.all()),
        valid_pixels_unchanged=True,
    )


def crop_mask(mask, box, size):
    return (
        np.asarray(
            Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255)
            .crop(box)
            .resize(size, Image.Resampling.NEAREST)
        )
        > 0
    )
