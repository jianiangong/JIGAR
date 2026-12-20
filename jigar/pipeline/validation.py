def validate_mask(path, size=None):
    from PIL import Image
    import numpy as np

    image = Image.open(path).convert("L")
    if size and image.size != size:
        raise ValueError(f"Mask size mismatch: {path}")
    mask = np.array(image) > 127
    if not 0 < int(mask.sum()) < mask.size:
        raise ValueError(f"Empty/full mask: {path}")
    return mask
