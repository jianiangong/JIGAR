from pathlib import Path
from ...pipeline.io import write_json, sha


def save_inputs(output, images):
    import numpy as np
    from PIL import Image

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if set(images) != {"image", "front", "far"}:
        raise ValueError("Expected image, front and far encoder inputs")
    arrays = {k: np.asarray(v) for k, v in images.items()}
    for key, a in arrays.items():
        if a.shape != (1, 3, 518, 518) or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key} encoder input")
        if a.min() < -1.00001 or a.max() > 1.00001:
            raise ValueError("Encoder inputs must use [-1,1]")
    names = dict(image="model_input_518.png", front="render_front_518.png", far="render_far_518.png")
    for key, a in arrays.items():
        rgb = np.clip((a[0].transpose(1, 2, 0) + 1) * 127.5, 0, 255).round().astype(np.uint8)
        Image.fromarray(rgb).save(output / names[key])
    np.savez_compressed(output / "model_inputs.npz", **arrays)
    write_json(
        output / "model_inputs.json",
        dict(
            source="actual tensors passed into shared image encoder; captured before encoding",
            tensor_layout="NCHW",
            value_range=[-1, 1],
            png_conversion="round(clip((x+1)*127.5,0,255)); PNG is a quantized preview",
            streams={
                k: dict(png=names[k], shape=list(a.shape), dtype=str(a.dtype)) for k, a in arrays.items()
            },
            exact_tensors="model_inputs.npz",
            artifacts={name: sha(output / name) for name in [*names.values(), "model_inputs.npz"]},
        ),
    )
