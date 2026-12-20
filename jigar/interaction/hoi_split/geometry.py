import torch
from torch import nn
from torch.nn import functional as F
import torch_scatter
from .vendor.point_transformer_v3.model import PointTransformerV3, SerializedPooling


def feature_grid(coord, feat, batch, proj, smooth, res, bound, batch_size):

    f = proj(feat)
    ijk = ((coord / (2 * bound) + 0.5) * (res - 1)).round().long().clamp(0, res - 1)
    linear = batch * (res**3) + ijk[:, 2] * res**2 + ijk[:, 1] * res + ijk[:, 0]
    dense = torch_scatter.scatter_mean(f, linear, dim=0, dim_size=batch_size * res**3)
    count = torch_scatter.scatter_add(
        torch.ones_like(linear, dtype=f.dtype), linear, dim_size=batch_size * res**3
    )
    dense = (
        torch.cat([dense, (count > 0).to(f.dtype)[:, None]], 1)
        .reshape(batch_size, res, res, res, 25)
        .permute(0, 4, 1, 2, 3)
    )
    return smooth(dense.contiguous())


class GeometryField(nn.Module):
    def __init__(
        self, coordinate_only=False, feature_bound=1.8, encoder_voxel=0.025, finest_feature_bound=None
    ):
        super().__init__()
        self.coordinate_only = coordinate_only
        if not (0 < feature_bound <= 1.8 and 0 < encoder_voxel <= 0.1):
            raise ValueError("Invalid feature-domain or encoder-voxel geometry")
        self.bound = float(feature_bound)
        finest = self.bound if finest_feature_bound is None else float(finest_feature_bound)
        if not 0 < finest <= self.bound:
            raise ValueError("Finest feature bound must fit in the base feature domain")
        self.bounds = (finest, self.bound, self.bound, self.bound)
        self.encoder_voxel = float(encoder_voxel)

        self.encoder_origin = 1.8
        self.resolutions = (64, 32, 16, 8)
        channels = (32, 64, 96, 192)
        if not coordinate_only:
            self.encoder = PointTransformerV3(
                in_channels=6,
                order=("z", "z-trans", "hilbert", "hilbert-trans"),
                stride=(2, 2, 2),
                enc_depths=(1, 1, 2, 2),
                enc_channels=channels,
                enc_num_head=(2, 4, 6, 12),
                enc_patch_size=(128, 128, 128, 128),
                cls_mode=True,
                enable_flash=False,
                upcast_attention=True,
                upcast_softmax=True,
                shuffle_orders=False,
                drop_path=0.0,
            )
            self.projections = nn.ModuleList(nn.Linear(c, 24) for c in channels)
            self.smooth = nn.ModuleList(
                nn.Sequential(
                    nn.Conv3d(25, 24, 3, padding=1),
                    nn.GELU(),
                    nn.Conv3d(24, 24, 3, padding=1),
                    nn.GELU(),
                )
                for _ in channels
            )
            self.global_proj = nn.Linear(channels[-1] * 2, 64)
        width = 3 if coordinate_only else 3 + 24 * 4 + 64
        self.head = nn.Sequential(
            nn.Linear(width, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def encode(self, surface, return_finest=False):
        if self.coordinate_only:
            return None
        batch_size, n, _ = surface.shape
        coord, feat = surface[:, :, :3].reshape(-1, 3), surface.reshape(-1, 6)
        batch = torch.arange(batch_size, device=surface.device).repeat_interleave(n)
        grid = torch.floor((coord + self.encoder_origin) / self.encoder_voxel).long()

        key = torch.cat([batch[:, None], grid], 1)
        unique, inverse = torch.unique(key, dim=0, return_inverse=True)
        coord = torch_scatter.scatter_mean(coord, inverse, dim=0)
        feat = torch_scatter.scatter_mean(feat, inverse, dim=0)
        for module in self.encoder.modules():
            if isinstance(module, SerializedPooling):
                module.shuffle_orders = self.training
        point = self.encoder(
            dict(coord=coord, feat=feat, grid_coord=unique[:, 1:].int(), batch=unique[:, 0])
        )
        levels = [point]
        while "pooling_parent" in levels[-1]:
            levels.append(levels[-1].pooling_parent)
        levels.reverse()
        grids = []
        for level, proj, smooth, res, bound in zip(
            levels, self.projections, self.smooth, self.resolutions, self.bounds
        ):
            grids.append(
                feature_grid(level.coord, level.feat, level.batch, proj, smooth, res, bound, batch_size)
            )
        deepest = levels[-1]
        mean = torch_scatter.scatter_mean(deepest.feat, deepest.batch, dim=0, dim_size=batch_size)
        maximum = torch_scatter.scatter_max(deepest.feat, deepest.batch, dim=0, dim_size=batch_size)[0]
        global_feature = self.global_proj(torch.cat([mean, maximum], 1))
        if return_finest:
            finest = levels[0]
            return (grids, global_feature), (finest.coord, finest.feat, finest.batch)
        return grids, global_feature

    def query_features(self, encoded, xyz):
        if self.coordinate_only:
            return xyz
        grids, scene = encoded
        samples = [
            F.grid_sample(
                g,
                (xyz / bound)[:, None, None],
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            .squeeze(2)
            .squeeze(2)
            .transpose(1, 2)
            for g, bound in zip(grids, self.bounds)
        ]

        return torch.cat([xyz, *samples, scene[:, None].expand(-1, xyz.shape[1], -1)], -1)

    def query(self, encoded, xyz):
        return self.head(self.query_features(encoded, xyz)).squeeze(-1)

    def forward(self, surface, xyz):
        return self.query(self.encode(surface), xyz)
