from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from PIL import Image

IMAGE_SHAPE = (3, 518, 518)
CONTEXT_SHAPE = (1370, 1024)


def load_image(path: str | Path) -> torch.Tensor:

    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    v = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return torch.from_numpy(v) * 2.0 - 1.0


class ImageContextEncoder:
    def __init__(self, device: str | torch.device = "cuda", output_dtype: torch.dtype = torch.bfloat16):
        from hy3dshape.models.conditioner import SingleImageEncoder

        if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Image context requires float16, bfloat16 or float32")
        self.device = torch.device(device)
        self.output_dtype = output_dtype
        self.image_encoder = (
            SingleImageEncoder(
                main_image_encoder={
                    "type": "DinoImageEncoder",
                    "kwargs": {
                        "version": "facebook/dinov2-large",
                        "image_size": 518,
                        "use_cls_token": True,
                    },
                },
                drop_ratio=0.0,
            )
            .to(device=self.device, dtype=torch.float16)
            .eval()
            .requires_grad_(False)
        )

    def __call__(self, image_batch: torch.Tensor) -> torch.Tensor:
        if not isinstance(image_batch, torch.Tensor) or image_batch.ndim != 4:
            raise ValueError("Expected a four-dimensional image batch tensor")
        if tuple(image_batch.shape[1:]) != IMAGE_SHAPE:
            raise ValueError(f"Expected image shape {IMAGE_SHAPE}")

        with torch.no_grad():
            context = self.image_encoder(image_batch)["main"]
        expected = (len(image_batch), *CONTEXT_SHAPE)
        if tuple(context.shape) != expected:
            raise RuntimeError(f"Expected image context shape {expected}")
        return context.to(dtype=self.output_dtype)
