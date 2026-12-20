import math
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import GeometryField, feature_grid


class ResidualGeometryField(nn.Module):
    def __init__(self, residual_bound=1.2, **base_kwargs):
        super().__init__()
        if base_kwargs.get("coordinate_only", False):
            raise ValueError("Residual field needs geometry encoder features")
        if not math.isfinite(residual_bound) or not 0 < residual_bound <= 1.8:
            raise ValueError("Invalid residual grid bound")
        self.base = GeometryField(**base_kwargs)
        self.residual_bound = float(residual_bound)
        self.residual_projection = nn.Linear(32, 24)
        self.residual_smooth = nn.Sequential(
            nn.Conv3d(25, 24, 3, padding=1), nn.GELU(), nn.Conv3d(24, 24, 3, padding=1), nn.GELU()
        )
        self.residual_head = nn.Sequential(
            nn.Linear(188, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        self.base.requires_grad_(False)
        self.base.eval()

    def encode(self, surface):
        with torch.no_grad():
            encoded, finest = self.base.encode(surface, return_finest=True)
        coord, feat, batch = finest
        extra = feature_grid(
            coord.detach(),
            feat.detach(),
            batch,
            self.residual_projection,
            self.residual_smooth,
            64,
            self.residual_bound,
            surface.shape[0],
        )
        return encoded, extra

    def query_components(self, encoded, xyz):
        original, extra = encoded
        features = self.base.query_features(original, xyz)
        base_logits = self.base.head(features).squeeze(-1)
        fine = (
            F.grid_sample(
                extra,
                (xyz / self.residual_bound)[:, None, None],
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            .squeeze(2)
            .squeeze(2)
            .transpose(1, 2)
        )
        delta = self.residual_head(torch.cat([features, fine, base_logits[..., None]], -1)).squeeze(-1)
        return base_logits + delta, base_logits, delta

    def query(self, encoded, xyz):
        return self.query_components(encoded, xyz)[0]

    def forward_components(self, surface, xyz):
        return self.query_components(self.encode(surface), xyz)

    def forward(self, surface, xyz):
        return self.forward_components(surface, xyz)[0]
