#!/usr/bin/env python3


from __future__ import annotations
import numpy as np
from scipy.ndimage import binary_dilation, binary_opening, distance_transform_edt, label, uniform_filter
from skimage.color import rgb2lab
from sklearn.mixture import GaussianMixture

MAX_FIT = 20000
RNG = np.random.default_rng(20260831)


def _fit(lab: np.ndarray, sel: np.ndarray, k: int) -> GaussianMixture | None:
    x = lab[sel]
    if len(x) < 50:
        return None
    if len(x) > MAX_FIT:
        x = x[np.random.default_rng(20260831).choice(len(x), MAX_FIT, replace=False)]
    k = min(k, max(1, len(x) // 25))
    return GaussianMixture(k, covariance_type="full", reg_covar=1e-3, random_state=0).fit(x)


def analyze(rgb: np.ndarray, mask: np.ndarray, scale: int = 1) -> dict:

    s = max(1, int(scale))
    lab = rgb2lab(rgb).reshape(-1, 3)
    d_in = distance_transform_edt(mask)
    d_out = distance_transform_edt(~mask)

    bg_ring = (~mask) & (d_out >= 1 * s) & (d_out <= 20 * s)
    fg_core = mask & (d_in > 6 * s)
    gm_bg = _fit(lab, bg_ring.ravel(), 2)
    gm_fg = _fit(lab, fg_core.ravel(), 3)
    if gm_bg is None or gm_fg is None:
        return {
            "ok": False,
            "removed": np.zeros_like(mask),
            "reason": "Could not fit the foreground and background distributions",
        }

    score = (gm_bg.score_samples(lab) - gm_fg.score_samples(lab)).reshape(mask.shape)

    L = lab[:, 0].reshape(mask.shape)
    w = 2 * int(2 * s) + 1
    var = np.maximum(uniform_filter(L * L, w) - uniform_filter(L, w) ** 2, 0.0)
    std = np.sqrt(var)
    flat_thr = float(np.percentile(std[bg_ring], 90)) if bg_ring.sum() else 0.0

    cand = mask & (score > 0) & (std <= flat_thr)
    return {
        "ok": True,
        "lab": lab,
        "score": score,
        "std": std,
        "flat_thr": flat_thr,
        "d_in": d_in,
        "bg_ring": bg_ring,
        "fg_core": fg_core,
        "cand": cand,
        "s": s,
    }


def clean_v1(rgb, mask, scale=1):
    a = analyze(rgb, mask, scale)
    if not a["ok"]:
        return mask.copy(), a
    s, cand = a["s"], a["cand"]
    band = mask & (a["d_in"] <= 1.5 * s)
    lab_c, n = label(cand)
    keep = {int(i) for i in np.unique(lab_c[band & cand]) if i > 0}
    removed = np.isin(lab_c, list(keep)) if keep else np.zeros_like(mask)
    if s > 1:
        removed = binary_opening(removed, np.ones((3, 3), bool))
    a["removed"] = removed & mask
    a["n_comp"] = n
    return mask & ~a["removed"], a


def clean_v2(rgb, mask, scale=1):

    import cv2

    a = analyze(rgb, mask, scale)
    if not a["ok"]:
        return mask.copy(), a
    s = a["s"]
    gc = np.full(mask.shape, cv2.GC_PR_FGD, np.uint8)
    gc[~mask] = cv2.GC_BGD
    gc[a["fg_core"]] = cv2.GC_FGD
    gc[a["cand"]] = cv2.GC_PR_BGD
    if not ((gc == cv2.GC_PR_BGD).any() or (gc == cv2.GC_BGD).any()) or not (
        (gc == cv2.GC_FGD).any() or (gc == cv2.GC_PR_FGD).any()
    ):
        a["removed"] = np.zeros_like(mask)
        a["note"] = "GrabCut needs foreground and background seeds"
        return mask.copy(), a
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(20260819)
    try:
        cv2.grabCut(np.ascontiguousarray(rgb[:, :, ::-1]), gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error as e:
        a["removed"] = np.zeros_like(mask)
        a["note"] = f"GrabCut failed with {e}"
        return mask.copy(), a
    keep_fg = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    removed = mask & ~keep_fg
    if s > 1:
        removed = binary_opening(removed, np.ones((3, 3), bool))
    a["removed"] = removed
    return mask & ~removed, a


def composite(rgb, mask):
    c = np.full(rgb.shape, 255, np.uint8)
    c[mask] = rgb[mask]
    return c


def overlay(rgb, mask, removed):

    c = composite(rgb, mask | removed).astype(np.float32)
    c[removed] = 0.35 * c[removed] + 0.65 * np.array([255.0, 0.0, 190.0])
    return np.clip(c, 0, 255).astype(np.uint8)


TILE = 24


def _box(x, r):
    return uniform_filter(x, size=2 * r + 1, mode="nearest")


def guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:

    mI = np.stack([_box(I[..., c], r) for c in range(3)], -1)
    mp = _box(p, r)
    mIp = np.stack([_box(I[..., c] * p, r) for c in range(3)], -1)
    cov = mIp - mI * mp[..., None]
    var = np.empty(I.shape[:2] + (3, 3), np.float64)
    for a in range(3):
        for b in range(3):
            var[..., a, b] = _box(I[..., a] * I[..., b], r) - mI[..., a] * mI[..., b]
    A = np.linalg.solve(var + eps * np.eye(3), cov[..., None])[..., 0]
    B = mp - (A * mI).sum(-1)
    return (np.stack([_box(A[..., c], r) for c in range(3)], -1) * I).sum(-1) + _box(B, r)


def _local_bg(rgb: np.ndarray, mask: np.ndarray, s: int):

    H, W = mask.shape
    g = max(8, TILE * s)
    ty, tx = (H + g - 1) // g, (W + g - 1) // g
    mu = np.zeros((ty, tx, 3))
    pinv = np.zeros((ty, tx, 3, 3))
    ok = np.zeros((ty, tx), bool)
    bg = ~mask
    for i in range(ty):
        for j in range(tx):
            y0, y1 = max(0, i * g - g), min(H, (i + 1) * g + g)
            x0, x1 = max(0, j * g - g), min(W, (j + 1) * g + g)
            sel = bg[y0:y1, x0:x1]
            if sel.sum() < 30:
                continue
            x = rgb[y0:y1, x0:x1][sel].astype(np.float64)
            mu[i, j] = x.mean(0)
            pinv[i, j] = np.linalg.inv(np.cov(x.T) + 4.0 * np.eye(3))
            ok[i, j] = True
    if not ok.any():
        return None
    iy, ix = np.nonzero(ok)
    for i in range(ty):
        for j in range(tx):
            if not ok[i, j]:
                k = int(np.argmin((iy - i) ** 2 + (ix - j) ** 2))
                mu[i, j], pinv[i, j] = mu[iy[k], ix[k]], pinv[iy[k], ix[k]]
    yy = np.clip(np.arange(H) // g, 0, ty - 1)[:, None].repeat(W, 1)
    xx = np.clip(np.arange(W) // g, 0, tx - 1)[None, :].repeat(H, 0)
    return mu[yy, xx], pinv[yy, xx]


def clean_v3(rgb, mask, scale=1):

    s = max(1, int(scale))
    lb = _local_bg(rgb, mask, s)
    if lb is None:
        return mask.copy(), {
            "ok": False,
            "removed": np.zeros_like(mask),
            "note": "Insufficient background samples",
        }
    muB, pinvB = lb
    d_in = distance_transform_edt(mask)
    d_out = distance_transform_edt(~mask)
    p = rgb.astype(np.float64)
    diff = p - muB
    d = np.sqrt(np.maximum(np.einsum("...i,...ij,...j->...", diff, pinvB, diff), 0.0))

    bg_ring = (~mask) & (d_out >= 1 * s) & (d_out <= 20 * s)
    d0 = float(np.percentile(d[bg_ring], 95)) if bg_ring.sum() else 1.0
    fg_core = mask & (d_in > 6 * s) & (d > d0)
    if fg_core.sum() < 50:
        fg_core = mask & (d_in > 3 * s)

    from sklearn.cluster import KMeans

    src = p[fg_core] if fg_core.sum() >= 64 else p[mask]
    k = int(min(5, max(1, len(src) // 200)))
    if len(src) > 20000:
        src = src[np.random.default_rng(0).choice(len(src), 20000, replace=False)]
    Fs = (
        KMeans(k, n_init=4, random_state=0).fit(src).cluster_centers_
        if k > 1
        else src.mean(0, keepdims=True)
    )

    best_a = np.zeros(mask.shape)
    best_r = np.full(mask.shape, np.inf)
    for Fk in Fs:
        dirv = Fk - muB
        nn = (dirv * dirv).sum(-1)
        ak = np.clip((diff * dirv).sum(-1) / np.maximum(nn, 1e-9), 0.0, 1.0)
        rk = np.linalg.norm(diff - ak[..., None] * dirv, axis=-1) / np.maximum(np.sqrt(nn), 1e-6)
        ak = np.where(np.sqrt(nn) < 8.0, 1.0, ak)
        upd = rk < best_r
        best_a[upd], best_r[upd] = ak[upd], rk[upd]
    a, resid = best_a, best_r

    ref = resid[fg_core]
    rthr = float(np.percentile(ref, 99)) if ref.size else 0.3
    a = np.where(resid > rthr, 1.0, a)

    a[~mask] = 0.0
    a[fg_core] = 1.0

    holes = binary_opening(mask & (a < 0.1), np.ones((3, 3), bool))
    lab_h, nh = label(holes)
    if nh:
        area = np.bincount(lab_h.ravel())
        holes = np.isin(lab_h, np.nonzero(area >= max(9, (3 * s) ** 2))[0][1:])
    near = binary_dilation(holes, np.ones((3, 3), bool), iterations=2 * s) | (d_in <= 1.5 * s)
    a = np.where(mask & ~near, 1.0, a)
    a = np.where(holes, 0.0, a)

    fg_hard = binary_opening(mask & (a > 0.9), np.ones((3, 3), bool)) & (d_in > 2 * s)
    bg_hard = (~mask) | (mask & (a < 0.1))
    a = np.where(fg_hard, 1.0, np.where(bg_hard, 0.0, a))
    unknown = mask & ~fg_hard & ~bg_hard
    band = binary_dilation(unknown, np.ones((3, 3), bool), iterations=max(1, s))
    af = np.clip(guided_filter(rgb.astype(np.float64) / 255.0, a, max(1, s), 1e-4), 0.0, 1.0)
    a = np.where(band, af, a)
    a[~mask] = 0.0
    a[fg_hard] = 1.0

    out = np.clip(p + (1.0 - a)[..., None] * (255.0 - muB), 0, 255).astype(np.uint8)
    out[~mask] = 255
    new_mask = a > 0.05
    return new_mask, {
        "ok": True,
        "alpha": a,
        "out": out,
        "d0": d0,
        "rthr": rthr,
        "note": "",
        "soft_px": int(((a > 0.02) & (a < 0.98)).sum()),
        "removed": mask & ~new_mask,
        "muB": muB,
        "fg_core": fg_core,
        "bg_ring": bg_ring,
    }


def clean_v4(
    rgb, mask, scale=1, *, protect=1.0, allow_r=3, rim_px=0, rim_k=1.6, morph_s=None, flat_s=None
):

    import cv2

    s = max(1, int(scale))
    lb = _local_bg(rgb, mask, s)
    if lb is None:
        return mask.copy(), {
            "ok": False,
            "removed": np.zeros_like(mask),
            "note": "Insufficient background samples",
        }
    muB, pinvB = lb
    p = rgb.astype(np.float64)
    diff = p - muB
    d_bg = np.sqrt(np.maximum(np.einsum("...i,...ij,...j->...", diff, pinvB, diff), 0.0))
    d_in = distance_transform_edt(mask)
    d_out = distance_transform_edt(~mask)
    bg_ring = (~mask) & (d_out >= 1 * s) & (d_out <= 20 * s)
    if bg_ring.sum() < 50:
        return mask.copy(), {
            "ok": False,
            "removed": np.zeros_like(mask),
            "note": "Fewer than 50 background samples",
        }

    q_bg = float(np.percentile(d_bg[bg_ring], 95))
    deep = mask & (d_in > 6 * s)
    q_fg = float(np.percentile(d_bg[deep], 25)) if deep.sum() >= 50 else q_bg * 3.0
    q_fg = max(q_fg * protect, q_bg * 1.5)

    ms = int(morph_s) if morph_s else s
    fs = int(flat_s) if flat_s else s
    L = rgb.astype(np.float64).mean(-1)
    w = 2 * int(2 * fs) + 1
    std = np.sqrt(np.maximum(_box(L * L, w) - _box(L, w) ** 2, 0.0))
    flat = std <= float(np.percentile(std[bg_ring], 90))

    gc = np.full(mask.shape, cv2.GC_PR_FGD, np.uint8)
    gc[~mask] = cv2.GC_BGD
    susp = mask & (d_bg < q_bg) & flat
    gc[susp] = cv2.GC_PR_BGD

    gc[mask & ((d_bg > q_fg) | (d_in > 6 * s))] = cv2.GC_FGD
    gc[susp] = np.where(d_bg[susp] < q_bg * 0.6, cv2.GC_PR_BGD, gc[susp])

    if not (gc == cv2.GC_PR_BGD).any():
        return mask.copy(), {
            "ok": True,
            "removed": np.zeros_like(mask),
            "note": "No probable background pixels to refine",
            "susp": susp,
        }
    if not ((gc == cv2.GC_FGD).any() or (gc == cv2.GC_PR_FGD).any()):
        return mask.copy(), {
            "ok": True,
            "removed": np.zeros_like(mask),
            "note": "No foreground pixels to refine",
        }
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)

    cv2.setRNGSeed(20260819)
    try:
        cv2.grabCut(np.ascontiguousarray(rgb[:, :, ::-1]), gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error as e:
        return mask.copy(), {
            "ok": False,
            "removed": np.zeros_like(mask),
            "note": f"GrabCut failed with {e}",
        }

    removed = mask & ~((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD))

    allow = binary_dilation(susp | (~mask), np.ones((3, 3), bool), iterations=allow_r * s)
    blocked = int((removed & ~allow).sum())
    removed &= allow
    removed = binary_opening(removed, np.ones((3, 3), bool))
    lab_r, nr = label(removed)
    if nr:
        area = np.bincount(lab_r.ravel())
        removed = np.isin(lab_r, np.nonzero(area >= max(4, (2 * ms) ** 2))[0][1:])
    new_mask = mask & ~removed
    rim_n = 0
    if rim_px > 0 and new_mask.any():
        rim = new_mask & (distance_transform_edt(new_mask) <= rim_px * s)
        rim_bad = rim & (d_bg < q_bg * rim_k)
        rim_n = int(rim_bad.sum())
        new_mask = new_mask & ~rim_bad
        removed = removed | rim_bad
    return new_mask, {
        "ok": True,
        "removed": removed,
        "susp": susp,
        "note": "",
        "q_bg": q_bg,
        "q_fg": q_fg,
        "blocked_px": blocked,
        "rim_px_cut": rim_n,
    }


def clean_upscaled(rgb, mask, scale=1, *, factor=3, **kw):

    from PIL import Image

    h, w = mask.shape
    H, W = h * factor, w * factor
    up_rgb = np.asarray(Image.fromarray(rgb).resize((W, H), Image.Resampling.BICUBIC))
    up_mask = (
        np.asarray(
            Image.fromarray((mask * 255).astype(np.uint8)).resize((W, H), Image.Resampling.NEAREST)
        )
        > 127
    )
    nm_up, info = clean_v4(up_rgb, up_mask, scale * factor, morph_s=scale, flat_s=scale, **kw)

    frac = nm_up.reshape(h, factor, w, factor).mean(axis=(1, 3))
    new_mask = mask & (frac >= 0.5)
    info["removed"] = mask & ~new_mask
    info["factor"] = factor
    return new_mask, info


def green_rim_cut(rgb, mask, scale=1, *, rim_px=2, k=1.2, floor=8.0, iters=2):

    m = mask.copy()
    a = rgb.astype(np.float64)
    g = np.maximum(a[..., 1] - np.maximum(a[..., 0], a[..., 2]), 0.0)
    s = max(1, int(scale))
    deep = m & (distance_transform_edt(m) > 4 * s)
    if deep.sum() < 50:
        deep = m
    tau = max(float(floor), float(np.percentile(g[deep], 99.9)) * float(k))
    cut_total = np.zeros_like(m)
    for _ in range(max(1, int(iters))):
        rim = m & (distance_transform_edt(m) <= rim_px * s)
        cut = rim & (g > tau)
        if not cut.any():
            break
        m = m & ~cut
        cut_total |= cut
    return m, {"tau": tau, "cut": cut_total, "cut_px": int(cut_total.sum())}


def clean_v5(rgb, mask, scale=1, *, rim_px=2, k=1.2, floor=8.0, iters=2, **kw):

    nm, info = clean_v4(rgb, mask, scale, **kw)
    nm2, gi = green_rim_cut(rgb, nm, scale, rim_px=rim_px, k=k, floor=floor, iters=iters)
    info = dict(info)
    info["removed"] = mask & ~nm2
    info["green_cut_px"] = gi["cut_px"]
    info["tau_green"] = round(gi["tau"], 1)
    return nm2, info


def polish_mask(mask, scale=1, *, min_comp_px=12, smooth_sigma=0.8, max_area_drop=0.03):

    from scipy.ndimage import gaussian_filter

    s = max(1, int(scale))
    m = mask.copy()

    def drop_small(x):
        lab, n = label(x)
        if not n:
            return x
        area = np.bincount(lab.ravel())
        thr = max(2, int(round(min_comp_px * s * s)))
        biggest = int(np.argmax(area[1:])) + 1 if len(area) > 1 else 0
        keep = [i for i in range(1, len(area)) if area[i] >= thr or i == biggest]
        return np.isin(lab, keep) if keep else x

    m = drop_small(m)
    n_before = int(m.sum())
    if smooth_sigma > 0 and n_before:
        sm = gaussian_filter(m.astype(np.float32), smooth_sigma * s) > 0.5
        drop = 1.0 - int(sm.sum()) / max(n_before, 1)
        if drop <= max_area_drop and sm.any():
            m = drop_small(sm)

    return m


def alpha_from_mask(mask, scale=1, *, sigma=0.7, sharpen=1.6):

    from scipy.ndimage import gaussian_filter

    s = max(1, int(scale))
    a = gaussian_filter(mask.astype(np.float32), sigma * s)
    a = np.clip((a - 0.5) * sharpen + 0.5, 0.0, 1.0)
    d_in = distance_transform_edt(mask)
    a[mask & (d_in > 2 * s)] = 1.0
    a[~mask & (distance_transform_edt(~mask) > 2 * s)] = 0.0
    return a


def clean_v6(
    rgb, mask, scale=1, *, min_comp_px=12, smooth_sigma=0.8, antialias=0.0, dilate_px=0.0, **kw
):

    nm, info = clean_v5(rgb, mask, scale, **kw)
    nm2 = polish_mask(nm, scale, min_comp_px=min_comp_px, smooth_sigma=smooth_sigma)
    if dilate_px > 0:
        it = max(1, int(round(dilate_px * max(1, int(scale)))))
        nm2 = binary_dilation(nm2, np.ones((3, 3), bool), iterations=it)
    info = dict(info)
    info["removed"] = mask & ~nm2
    info["polish_dropped_px"] = int((nm & ~nm2).sum())
    info["polish_added_px"] = int((nm2 & ~nm).sum())
    if antialias > 0:
        a = alpha_from_mask(nm2, scale, sigma=antialias)
        info["alpha"] = a
        info["out"] = np.clip(
            rgb.astype(np.float64) * a[..., None] + 255.0 * (1.0 - a[..., None]), 0, 255
        ).astype(np.uint8)
    return nm2, info
