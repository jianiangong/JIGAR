import torch
from torch import nn
from torch.nn import functional as F


def knn_edges(x, k, radius):
    with torch.no_grad():
        n = len(x)
        if n < 2:
            return torch.zeros((n, 1), dtype=torch.long, device=x.device), x.new_zeros(
                (n, 1), dtype=torch.bool
            )
        d = torch.cdist(x, x)
        d.fill_diagonal_(float("inf"))
        distance, index = d.topk(min(k, n - 1), largest=False, sorted=True)
        return index, distance <= radius


def soft_grid(x, features, res, bound):

    u = ((x / (2 * bound) + 0.5) * (res - 1)).clamp(0, res - 1)
    low = u.floor().long()
    fraction = u - low
    flat = features.new_zeros((res**3, features.shape[-1]))
    mass = features.new_zeros((res**3, 1))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                offset = low.new_tensor([a, b, c])
                ijk = (low + offset).clamp_max(res - 1)
                weight = torch.where(offset.bool(), fraction, 1 - fraction).prod(-1, keepdim=True)
                idx = ijk[:, 2] * res**2 + ijk[:, 1] * res + ijk[:, 0]
                flat.index_add_(0, idx, features * weight)
                mass.index_add_(0, idx, weight)

    grid = torch.cat([flat / mass.clamp_min(1e-4), mass.clamp_max(1)], -1)
    return grid.reshape(res, res, res, -1).permute(3, 0, 1, 2).contiguous()


class GraphCorrection(nn.Module):
    def __init__(
        self,
        width=32,
        fine_k=12,
        coarse_k=8,
        fine_radius=0.16,
        coarse_radius=0.65,
        coarse_voxel=0.20,
        resolution=48,
        bound=1.2,
    ):
        super().__init__()
        self.width = width
        self.fine_k = fine_k
        self.coarse_k = coarse_k
        self.fine_radius = fine_radius
        self.coarse_radius = coarse_radius
        self.coarse_voxel = coarse_voxel
        self.resolution = resolution
        self.bound = bound
        self.embed = nn.Sequential(
            nn.Linear(167, width), nn.SiLU(), nn.Linear(width, width), nn.LayerNorm(width)
        )
        self.affinity = nn.Sequential(nn.Linear(width * 2 + 9, 48), nn.SiLU(), nn.Linear(48, 1))
        self.fine_update = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width))
        self.coarse_update = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.fusion = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width))
        self.projection = nn.Linear(width, 24)
        self.smooth = nn.Sequential(
            nn.Conv3d(25, 24, 3, padding=1), nn.GELU(), nn.Conv3d(24, 24, 3, padding=1), nn.GELU()
        )
        self.head = nn.Sequential(nn.Linear(28, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def message(self, x, normals, h, prob, index, valid, update):
        neighbor = h[index]
        center = h[:, None].expand_as(neighbor)
        delta = x[index] - x[:, None]
        distance = delta.norm(dim=-1, keepdim=True)
        direction = delta / distance.clamp_min(1e-6)
        a = (normals[:, None] * direction).sum(-1, keepdim=True).abs()
        b = (normals[index] * direction).sum(-1, keepdim=True).abs()
        normal_dot = (normals[:, None] * normals[index]).sum(-1, keepdim=True)
        pa = prob[:, None, None].expand(-1, index.shape[1], -1)
        pb = prob[index, None]
        geometry = torch.cat(
            (
                delta.abs(),
                distance,
                normal_dot,
                (a + b) * 0.5,
                (a - b).abs(),
                (pa + pb) * 0.5,
                (pa - pb).abs(),
            ),
            -1,
        )
        logits = self.affinity(
            torch.cat(((center + neighbor) * 0.5, (center - neighbor).abs(), geometry), -1)
        ).squeeze(-1)
        weight = logits.sigmoid() * valid
        mean = (weight[..., None] * neighbor).sum(1) / weight.sum(1, keepdim=True).clamp_min(1e-6)
        active = valid.any(1, keepdim=True).to(h.dtype)
        h = h + active * update(torch.cat((h, mean - h), -1))
        return h, dict(logits=logits, index=index, valid=valid)

    def encode_one(self, surface, features, logits):
        x = surface[:, :3]
        normals = F.normalize(surface[:, 3:], dim=-1)
        prob = logits.sigmoid()
        h = self.embed(torch.cat((features, normals, logits[:, None]), -1))
        fine_index, fine_valid = knn_edges(x, self.fine_k, self.fine_radius)
        h, fine = self.message(x, normals, h, prob, fine_index, fine_valid, self.fine_update)
        with torch.no_grad():
            _, inverse = torch.unique(
                torch.floor(x / self.coarse_voxel).long(), dim=0, return_inverse=True
            )
        count = torch.bincount(inverse).to(h.dtype)[:, None]

        def pool(value):
            return value.new_zeros((len(count), value.shape[-1])).index_add_(0, inverse, value) / count

        cx = pool(x)
        cn = F.normalize(pool(normals), dim=-1)
        ch = pool(h)
        cp = pool(prob[:, None]).squeeze(-1)
        ci, cv = knn_edges(cx, self.coarse_k, self.coarse_radius)
        ch, coarse = self.message(cx, cn, ch, cp, ci, cv, self.coarse_update)

        ch, _ = self.message(cx, cn, ch, cp, ci, cv, self.coarse_update)
        h = h + self.fusion(torch.cat((h, ch[inverse]), -1))
        grid = soft_grid(x, self.projection(h), self.resolution, self.bound)
        return grid, dict(fine=fine, coarse=coarse, inverse=inverse, coarse_count=count.squeeze(-1))

    def encode(self, surface, features, logits):
        grids = []
        relations = []
        for sf, feat, score in zip(surface, features, logits):
            g, r = self.encode_one(sf, feat, score)
            grids.append(g)
            relations.append(r)
        return self.smooth(torch.stack(grids)), relations

    def query(self, grid, xyz, base_logits):
        features = (
            F.grid_sample(
                grid,
                (xyz / self.bound)[:, None, None],
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            .squeeze(2)
            .squeeze(2)
            .transpose(1, 2)
        )
        return self.head(torch.cat((xyz, features, base_logits[..., None]), -1)).squeeze(-1)


class StructureField(nn.Module):
    def __init__(self, p2, structure):
        super().__init__()
        self.p2 = p2
        self.structure = GraphCorrection(**structure)
        self.capture_relations = False
        self.relations = []

    def encode(self, surface):
        base = self.p2.encode(surface)
        xyz = surface[:, :, :3]
        features = self.p2.base.query_features(base[0], xyz)
        scores = self.p2.query(base, xyz)
        grid, relations = self.structure.encode(surface, features, scores)
        if self.capture_relations:
            self.relations.append(relations)
        return base, grid

    def query(self, encoded, xyz):
        base, grid = encoded
        logits = self.p2.query(base, xyz)
        return logits + self.structure.query(grid, xyz, logits)

    def forward(self, surface, xyz):
        return self.query(self.encode(surface), xyz)
