from __future__ import annotations

import numpy as np
import torch

from .camera import project_perspective, reflect_depth
from .render_constants import (
    CONTEXT_DIM,
    RENDER_SIZE,
    RENDER_SUPERSAMPLE,
    RENDER_TOKENS,
)
from .raster import DEFAULT_LIGHTING, LIGHTING, rasterize, shade

GRID = 37


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class RenderConditionBuilder:
    def __init__(
        self,
        encoder,
        faces: np.ndarray,
        *,
        device,
        size: int = RENDER_SIZE,
        supersample: int = RENDER_SUPERSAMPLE,
        value_range: tuple[float, float] = (-1.0, 1.0),
        lighting: str = DEFAULT_LIGHTING,
        far_mode: str = "reflect",
    ):

        self.value_range = (float(value_range[0]), float(value_range[1]))
        if self.value_range not in {(-1.0, 1.0), (0.0, 1.0)}:
            raise ValueError("The value range must be [-1, 1] or [0, 1]")

        if lighting not in LIGHTING:
            raise ValueError(f"Unknown lighting preset {lighting!r}")
        self.lighting = str(lighting)

        if far_mode not in ("reflect", "backface"):
            raise ValueError("far_mode must be reflect or backface")
        self.far_mode = str(far_mode)
        self.encoder = encoder
        self.device = torch.device(device)
        self.size = int(size)
        self.supersample = int(supersample)
        self.faces = torch.as_tensor(np.ascontiguousarray(faces), dtype=torch.long, device=self.device)

    def render_images(
        self,
        vertices_aligned,
        normals_aligned,
        aligned_to_cam,
        camera,
        orig_to_crop,
        *,
        stream: str = "front",
    ) -> torch.Tensor:

        images = []
        for b in range(len(vertices_aligned)):
            T = aligned_to_cam[b].to(torch.float64).cpu().numpy()
            v = vertices_aligned[b].to(torch.float64).cpu().numpy()
            n = normals_aligned[b].to(torch.float64).cpu().numpy()
            cam = v @ T[:3, :3].T + T[:3, 3]
            cam_n = n @ T[:3, :3].T
            cam_n = cam_n / np.maximum(np.linalg.norm(cam_n, axis=-1, keepdims=True), 1e-12)
            pick = "near"
            if stream == "far":
                if self.far_mode == "reflect":
                    cam, cam_n = reflect_depth(cam, cam_n)
                else:
                    cam_n = -cam_n
                    pick = "far"
            elif stream != "front":
                raise ValueError(f"Unknown render stream {stream!r}")
            intr = camera[b].to(torch.float64).cpu().numpy()
            uv = project_perspective(
                cam,
                {"fx": float(intr[0]), "fy": float(intr[1]), "cx": float(intr[2]), "cy": float(intr[3])},
                orig_to_crop[b].to(torch.float64).cpu().numpy(),
            )
            ss = self.size * self.supersample
            uv_t = torch.as_tensor(uv * self.supersample, dtype=torch.float32, device=self.device)
            cam_t = torch.as_tensor(cam, dtype=torch.float32, device=self.device)
            nrm_t = _unit(torch.as_tensor(cam_n, dtype=torch.float32, device=self.device))
            depth = (-cam_t[:, 2]).clamp_min(1e-6)
            nrm, _dep, cov = rasterize(uv_t, depth, self.faces, nrm_t, ss, device=self.device, pick=pick)
            img = shade(nrm, cov, self.lighting)
            if self.supersample > 1:
                img = img.view(self.size, self.supersample, self.size, self.supersample, 3).mean(
                    dim=(1, 3)
                )
            chw = img.permute(2, 0, 1)
            if self.value_range == (-1.0, 1.0):
                chw = chw * 2.0 - 1.0
            images.append(chw)
        return torch.stack(images, dim=0)

    def build(
        self,
        vertices_aligned,
        normals_aligned,
        aligned_to_cam,
        camera,
        orig_to_crop,
        *,
        streams=("front",),
        image_sink=None,
    ) -> dict[str, torch.Tensor]:

        out = {}
        for stream in streams:
            images = self.render_images(
                vertices_aligned, normals_aligned, aligned_to_cam, camera, orig_to_crop, stream=stream
            )
            if image_sink is not None:
                image_sink(stream, images)
            tokens = self.encoder(images)[:, 1:, :]
            if tokens.shape[1] != RENDER_TOKENS or tokens.shape[-1] != CONTEXT_DIM:
                raise RuntimeError("Unexpected number or width of render tokens")
            out[stream] = tokens
        return out

    def token_rms(self, tokens: torch.Tensor) -> float:

        return float(tokens.detach().float().pow(2).mean().sqrt())
