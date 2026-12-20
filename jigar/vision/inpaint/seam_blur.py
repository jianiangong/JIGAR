import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_dilation, distance_transform_edt


def soften_seam(image, valid, band_at_512=16, sigma_at_512=4):
    rgb = np.asarray(image.convert("RGB"))
    valid = np.asarray(valid, bool)
    scale = max(image.size) / 512
    if valid.shape != rgb.shape[:2]:
        raise ValueError("Shape mismatch")

    seam = (valid & binary_dilation(~valid)) | (~valid & binary_dilation(valid))
    if not seam.any():
        return image.copy(), np.zeros(valid.shape, np.float32), dict(seam_pixels=0, changed_pixels=0)
    dist = distance_transform_edt(~seam)
    t = np.clip(1 - dist / (band_at_512 * scale), 0, 1)
    alpha = t * t * (3 - 2 * t)
    blurred = gaussian_filter(
        rgb.astype(np.float32), sigma=(sigma_at_512 * scale, sigma_at_512 * scale, 0), mode="reflect"
    )
    out = (
        np.rint(rgb * (1 - alpha[..., None]) + blurred * alpha[..., None]).clip(0, 255).astype(np.uint8)
    )
    assert np.array_equal(out[alpha == 0], rgb[alpha == 0])
    return (
        Image.fromarray(out),
        alpha,
        dict(
            seam_pixels=int(seam.sum()),
            band_model_px=band_at_512 * scale,
            sigma_model_px=sigma_at_512 * scale,
            changed_pixels=int(np.any(out != rgb, axis=-1).sum()),
            note="Softens both sides of truncation, including foreground only inside the narrow seam band; does not reconstruct missing geometry",
        ),
    )
