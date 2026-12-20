import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from PIL import Image


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def progressive_blur(image, foreground, guard=6, transition=80, sigma_max=16):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    foreground = np.asarray(foreground, bool)
    if foreground.shape != rgb.shape[:2] or not foreground.any():
        raise ValueError("Expected nonempty aligned HOI mask")
    scale = max(image.size) / 512
    guard *= scale
    transition *= scale
    sigma_max *= scale
    distance = distance_transform_edt(~foreground)
    protected = distance <= guard
    weight = (~protected).astype(np.float32)
    if not weight.any():
        return image.copy(), dict(all_protected=True), np.zeros_like(distance)

    t = smoothstep((distance - guard) / transition)
    sigma = t * sigma_max

    alpha = smoothstep((distance - guard) / (transition * 0.6))
    levels = np.array([0, 1, 2, 4, 8, 16], dtype=float) * scale
    levels = levels[levels <= sigma_max]
    if levels[-1] < sigma_max:
        levels = np.append(levels, sigma_max)
    planes = [rgb]
    for s in levels[1:]:
        den = gaussian_filter(weight, sigma=s, mode="reflect")
        num = gaussian_filter(rgb * weight[..., None], sigma=(s, s, 0), mode="reflect")
        plane = num / np.maximum(den[..., None], 1e-6)
        plane[den < 1e-6] = rgb[den < 1e-6]
        planes.append(plane)
    blurred = np.zeros_like(rgb)
    for i in range(len(levels) - 1):
        take = (sigma >= levels[i]) & (
            sigma <= levels[i + 1] if i == len(levels) - 2 else sigma < levels[i + 1]
        )
        a = ((sigma[take] - levels[i]) / (levels[i + 1] - levels[i])).astype(np.float32)
        blurred[take] = (1 - a[:, None]) * planes[i][take] + a[:, None] * planes[i + 1][take]
    out = (
        np.rint(rgb * (1 - alpha[..., None]) + blurred * alpha[..., None]).clip(0, 255).astype(np.uint8)
    )
    assert np.array_equal(out[protected], rgb.astype(np.uint8)[protected])
    return (
        Image.fromarray(out),
        dict(
            method="distance_dependent_multiscale_normalized_gaussian",
            guard_model_px=guard,
            transition_model_px=transition,
            max_sigma_model_px=sigma_max,
            opacity_transition_model_px=transition * 0.6,
            protected_pixels=int(protected.sum()),
            protected_pixels_unchanged=True,
            foreground_colors_excluded_from_blur=True,
        ),
        sigma,
    )
