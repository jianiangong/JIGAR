from __future__ import annotations

import time

import numpy as np


def umeyama(X, Y, w=None, *, with_scale=True):

    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    w = np.ones(len(X)) if w is None else np.asarray(w, np.float64)
    sw = float(w.sum())
    if sw <= 0 or len(X) < 3:
        raise ValueError("Rigid alignment needs at least three points and positive total weight")
    mx = (w[:, None] * X).sum(0) / sw
    my = (w[:, None] * Y).sum(0) / sw
    Xc, Yc = X - mx, Y - my
    Sxy = (w[:, None] * Yc).T @ Xc / sw
    U, D, Vt = np.linalg.svd(Sxy)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_x = float((w * (Xc**2).sum(1)).sum() / sw)
    s = float((D * np.diag(S)).sum() / var_x) if (with_scale and var_x > 1e-18) else 1.0
    t = my - s * (R @ mx)
    return R, t, s


FINGER_ROWS = {
    "index": [0, 1, 2],
    "middle": [3, 4, 5],
    "little": [6, 7, 8],
    "ring": [9, 10, 11],
    "thumb": [12, 13, 14],
}


def topology(mano_pkl):
    from ..mano_tables import read_tables

    m = read_tables(mano_pkl)
    part = m["weights"].argmax(1)
    return dict(
        faces=np.asarray(m["faces"], np.int64),
        part=part,
        palm_prox=np.isin(part, [0, 1, 4, 7, 10, 13]),
        palm=np.isin(part, [0]),
    )


def align(case, cfg, topo):

    from scipy.spatial import cKDTree
    from . import intake

    V, F, mm = case["V"], case["F"], case["mm_per_unit"]
    cond, hand = case["cond"], case["hand"]
    faces, part = topo["faces"], topo["part"]

    tgt = V[hand]
    if len(tgt) < 100:
        raise ValueError(
            f"Only {len(tgt)} target points are available for rigid alignment, at least 100 are required"
        )
    Ntgt = intake.vertex_normals(V, F)[hand]
    Ncond = intake.vertex_normals(cond, faces)
    tree = cKDTree(tgt)

    iters = int(cfg["rigid_iters"])
    tr0, tr1 = float(cfg["rigid_trunc_start_mm"]), float(cfg["rigid_trunc_mm"])
    ncos = float(cfg["rigid_normal_cos"])
    free_scale = bool(cfg["rigid_free_scale"])
    m_scale = topo[cfg["rigid_scale_from"]] if cfg["rigid_scale_from"] != "all" else np.ones(778, bool)

    R, t, s = np.eye(3), np.zeros(3), 1.0
    cur = cond.copy()
    trace, stop = [], "reached_max_iters"
    t0 = time.time()
    for it in range(iters):
        frac = it / max(iters - 1, 1)
        tr = tr0 * (tr1 / tr0) ** frac if tr0 > tr1 else tr1
        d, j = tree.query(cur, workers=-1)
        cosn = np.einsum("ij,ij->i", Ncond @ R.T, Ntgt[j])
        ok = (d * mm <= tr) & (cosn > ncos)
        if int(ok.sum()) < int(cfg["rigid_min_support"]):
            stop = f"too_few_correspondences_at_iter_{it}"
            break

        if free_scale:
            ms = ok & m_scale
            if int(ms.sum()) >= 3:
                s = umeyama(cond[ms], tgt[j][ms], with_scale=True)[2]
        R, t, _ = umeyama(s * cond[ok], tgt[j][ok], with_scale=False)
        new = s * (cond @ R.T) + t
        step = float(np.abs(new - cur).max() * mm)
        cur = new
        trace.append(
            dict(
                iter=it,
                trunc_mm=round(tr, 2),
                matched=int(ok.sum()),
                scale=round(s, 4),
                step_mm=round(step, 4),
                residual_mm=round(float(np.median(d[ok] * mm)), 3),
            )
        )
        if step < 0.01:
            stop = f"converged_at_iter_{it}"
            break

    d, j = tree.query(cur, workers=-1)
    cosn = np.einsum("ij,ij->i", Ncond @ R.T, Ntgt[j])
    ok = (d * mm <= tr1) & (cosn > ncos)
    dmm = d * mm
    per_finger = {}
    for nm, rows in FINGER_ROWS.items():
        sel = np.isin(part, [r + 1 for r in rows])
        per_finger[nm] = dict(
            support=round(float(ok[sel].mean()), 3), residual_mm=round(float(np.median(dmm[sel])), 2)
        )
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    moved = np.linalg.norm(cur - cond, axis=1) * mm
    rep = dict(
        mode="rigid",
        iterations=len(trace),
        stop=stop,
        seconds=round(time.time() - t0, 2),
        transform=dict(
            scale=round(s, 4),
            rotation_deg=round(ang, 2),
            translation_mm=[round(float(x) * mm, 2) for x in t],
            rotation=[[round(float(x), 6) for x in r] for r in R],
        ),
        residual_mm=dict(
            median=round(float(np.median(dmm)), 2),
            p90=round(float(np.percentile(dmm, 90)), 2),
            matched_median=round(float(np.median(dmm[ok])), 2) if ok.any() else None,
        ),
        support=dict(overall=round(float(ok.mean()), 3), per_finger=per_finger),
        displacement_from_cond_mm=dict(
            median=round(float(np.median(moved)), 2), p90=round(float(np.percentile(moved, 90)), 2)
        ),
        trace=trace,
    )
    warn = []
    lo, hi = [float(x) for x in cfg["scale_guard"]]
    if not lo <= s <= hi:
        warn.append(f"The estimated scale {s:.3f} falls outside [{lo}, {hi}]")
    weak = [n for n, v in per_finger.items() if v["support"] < 0.3]
    if weak:
        warn.append(f"Fingers with less than 30% support include {weak}")
    if float(np.median(dmm)) > 12.0:
        warn.append(f"Median rigid fit residual is {np.median(dmm):.1f} mm")
    rep["warnings"] = warn
    return cur, rep
