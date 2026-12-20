#!/usr/bin/env python3


from __future__ import annotations

import numpy as np
import torch

BASE_COLOR = (0.60, 0.60, 0.60)
BACKGROUND = 1.0
LIGHT = (0.30, 0.45, 0.84)
VIEW = (0.0, 0.0, 1.0)
DIFFUSE_GAIN, AMBIENT = 0.62, 0.24
SPEC_KS, SPEC_POWER = 0.45, 28.0
BUCKETS = (4, 8, 16, 32, 64, 128, 256)


IDX_BITS = 26
IDX_MASK = (1 << IDX_BITS) - 1
PIXEL_CENTER = 0.5
COVER_FRACTION = 0.01


def _unit(v, dim=-1):
    return v / v.norm(dim=dim, keepdim=True).clamp_min(1e-12)


def rasterize(uv, depth, faces, vertex_normals, size, *, device, pick: str = "near"):

    tri_uv = uv[faces]
    tri_z = depth[faces]
    inv_z = 1.0 / tri_z

    lo = tri_uv.amin(dim=1).floor()
    hi = tri_uv.amax(dim=1).ceil()
    lo = lo.clamp(0, size - 1)
    hi = hi.clamp(0, size - 1)
    side = (hi - lo + 1).amax(dim=1)

    ax, ay = tri_uv[:, 0, 0], tri_uv[:, 0, 1]
    bx, by = tri_uv[:, 1, 0], tri_uv[:, 1, 1]
    cx, cy = tri_uv[:, 2, 0], tri_uv[:, 2, 1]
    area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    alive = area.abs() > 1e-9

    if pick not in ("near", "far"):
        raise ValueError("Choose near or far for the raster depth")
    INF = torch.iinfo(torch.int64).max

    fill = INF if pick == "near" else -1
    reduce_op = "amin" if pick == "near" else "amax"
    zbuf = torch.full((size * size,), fill, dtype=torch.int64, device=device)
    cand_bary, cand_face = [], []
    offset = 0

    for k in BUCKETS:
        sel = alive & (side <= k) & (side > (k // 2 if k > BUCKETS[0] else 0))
        n = int(sel.sum())
        if n == 0:
            continue
        idx = sel.nonzero(as_tuple=True)[0]
        grid = torch.arange(k, device=device, dtype=torch.float32)
        gx, gy = torch.meshgrid(grid, grid, indexing="xy")
        px = lo[idx, 0:1] + gx.reshape(1, -1)
        py = lo[idx, 1:2] + gy.reshape(1, -1)
        inside_img = (px <= hi[idx, 0:1]) & (py <= hi[idx, 1:2]) & (px < size) & (py < size)

        cxp, cyp = px + PIXEL_CENTER, py + PIXEL_CENTER
        w0 = (bx[idx, None] - cxp) * (cy[idx, None] - cyp) - (cx[idx, None] - cxp) * (
            by[idx, None] - cyp
        )
        w1 = (cx[idx, None] - cxp) * (ay[idx, None] - cyp) - (ax[idx, None] - cxp) * (
            cy[idx, None] - cyp
        )
        w2 = (ax[idx, None] - cxp) * (by[idx, None] - cyp) - (bx[idx, None] - cxp) * (
            ay[idx, None] - cyp
        )
        inv_area = 1.0 / area[idx, None]
        l0, l1, l2 = w0 * inv_area, w1 * inv_area, w2 * inv_area
        hit = inside_img & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not bool(hit.any()):
            continue

        inv_zp = l0 * inv_z[idx, 0:1] + l1 * inv_z[idx, 1:2] + l2 * inv_z[idx, 2:3]
        zp = 1.0 / inv_zp.clamp_min(1e-12)
        pix = (py.long() * size + px.long())[hit]
        zval = zp[hit].float()
        m = int(hit.sum())
        local = torch.arange(m, device=device, dtype=torch.int64) + offset

        bits = zval.clamp_min(0).view(torch.int32).to(torch.int64) & 0x7FFFFFFF
        key = (bits << IDX_BITS) | (local & IDX_MASK)
        zbuf.scatter_reduce_(0, pix, key, reduce=reduce_op)

        pw = torch.stack([l0 * inv_z[idx, 0:1], l1 * inv_z[idx, 1:2], l2 * inv_z[idx, 2:3]], dim=-1)[hit]
        cand_bary.append(pw / pw.sum(dim=-1, keepdim=True).clamp_min(1e-12))
        cand_face.append(idx[:, None].expand_as(hit)[hit])
        offset += m
        if offset >= (1 << IDX_BITS):
            raise RuntimeError("Raster index exceeds the available bits")

    cover = zbuf != fill
    nrm = torch.zeros(size * size, 3, device=device)
    dep = torch.zeros(size * size, device=device)
    if bool(cover.any()):
        bary = torch.cat(cand_bary)
        face = torch.cat(cand_face)
        win = zbuf[cover] & IDX_MASK
        f = face[win]
        b = bary[win]
        vn = vertex_normals[faces[f]]
        nrm[cover] = _unit((vn * b[..., None]).sum(dim=1))
        vz = depth[faces[f]]
        dep[cover] = (vz * b).sum(dim=1)
    return (nrm.view(size, size, 3), dep.view(size, size), cover.view(size, size))


LIGHTING = {
    "now": dict(base=0.60, gain=0.62, amb=0.24, ks=0.45, fill=0.0),
    "fill": dict(base=0.72, gain=0.50, amb=0.44, ks=0.35, fill=0.20),
}
DEFAULT_LIGHTING = "now"


def shade(normals, cover, lighting: str = DEFAULT_LIGHTING):

    if lighting not in LIGHTING:
        raise ValueError(f"Unknown lighting preset {lighting!r}")
    p = LIGHTING[lighting]
    device = normals.device
    L = _unit(torch.tensor(LIGHT, device=device, dtype=torch.float32), dim=0)
    V = torch.tensor(VIEW, device=device, dtype=torch.float32)

    base = torch.full((3,), float(p["base"]), device=device, dtype=torch.float32)
    d = (normals @ L).clamp(0, 1) * p["gain"] + p["amb"]
    if p["fill"] > 0:
        d = d + (normals @ (-L)).clamp(0, 1) * p["fill"]
    h = _unit(L + V, dim=0)
    s = (normals @ h).clamp(0, 1) ** SPEC_POWER * p["ks"]
    img = (base[None, None] * d[..., None] + s[..., None]).clamp(0, 1)
    return torch.where(cover[..., None], img, torch.full_like(img, BACKGROUND))


def render(
    vertices_cam,
    faces,
    vertex_normals_cam,
    project,
    size,
    *,
    device,
    supersample: int = 1,
    lighting: str = DEFAULT_LIGHTING,
):

    ss = size * supersample
    uv = project(vertices_cam)
    if isinstance(uv, np.ndarray):
        uv = torch.from_numpy(uv)
    uv = uv.to(device=device, dtype=torch.float32) * supersample
    v = vertices_cam if torch.is_tensor(vertices_cam) else torch.from_numpy(vertices_cam)
    v = v.to(device=device, dtype=torch.float32)
    vn = (
        vertex_normals_cam
        if torch.is_tensor(vertex_normals_cam)
        else torch.from_numpy(vertex_normals_cam)
    )
    vn = _unit(vn.to(device=device, dtype=torch.float32))
    f = faces if torch.is_tensor(faces) else torch.from_numpy(np.ascontiguousarray(faces))
    f = f.to(device=device, dtype=torch.long)
    depth = (-v[:, 2]).clamp_min(1e-6)

    nrm, dep, cov = rasterize(uv, depth, f, vn, ss, device=device)
    img = shade(nrm, cov, lighting)
    if supersample > 1:

        def down(x, ch):
            x = x.view(size, supersample, size, supersample, ch)
            return x.mean(dim=(1, 3))

        img = down(img, 3)
        w = cov.float().view(size, supersample, size, supersample).sum(dim=(1, 3))
        nrm = down(nrm * cov[..., None], 3) * (supersample**2) / w.clamp_min(1)[..., None]
        nrm = _unit(nrm)
        dep = (dep * cov).view(size, supersample, size, supersample).sum(dim=(1, 3)) / w.clamp_min(1)
        cov = w >= max(1.0, (supersample**2) * COVER_FRACTION)
    return img, nrm, dep, cov
