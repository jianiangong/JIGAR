from __future__ import annotations

from pathlib import Path

import numpy as np

PC_SIZE = 81920
OVERSAMPLE = 500_000
DECODE_BOUND = 1.01


def clean_degenerate_faces(mesh):

    vertices = np.asarray(mesh.vertices, np.float64)
    if not np.isfinite(vertices).all():
        raise ValueError("Object vertices contain NaN or infinity")
    triangles = np.asarray(mesh.triangles, np.float64)
    if not len(triangles):
        raise ValueError("The object mesh has no triangles")
    a = triangles[:, 1] - triangles[:, 0]
    b = triangles[:, 2] - triangles[:, 0]
    sa = np.abs(a).max(axis=1)
    sb = np.abs(b).max(axis=1)
    cross = np.cross(a / np.where(sa == 0, 1, sa)[:, None], b / np.where(sb == 0, 1, sb)[:, None])
    if not np.isfinite(cross).all():
        raise ValueError("The face cross products contain NaN or infinity")
    bad = (sa == 0) | (sb == 0) | np.all(cross == 0, axis=1)
    if bad.all():
        raise ValueError("Every triangle is degenerate")
    cleaned = mesh.copy()
    cleaned.update_faces(~bad)
    cleaned.remove_unreferenced_vertices()
    report = dict(
        policy="remove_exact_zero_area_only",
        input_faces=int(len(mesh.faces)),
        output_faces=int(len(cleaned.faces)),
        removed_faces=int(bad.sum()),
        removed_face_indices=np.flatnonzero(bad).tolist(),
        removed_unreferenced_vertices=int(len(mesh.vertices) - len(cleaned.vertices)),
        area_before=float(mesh.area),
        area_after=float(cleaned.area),
        bbox_unchanged=bool(np.array_equal(mesh.bounds, cleaned.bounds)),
        valid_vertex_coordinates_and_winding_preserved=True,
    )
    return cleaned, report


def _surface_normals(mesh):

    triangles = np.asarray(mesh.triangles, np.float64)
    a = triangles[:, 1] - triangles[:, 0]
    b = triangles[:, 2] - triangles[:, 0]
    sa, sb = np.abs(a).max(axis=1), np.abs(b).max(axis=1)
    if not np.isfinite(triangles).all() or (sa == 0).any() or (sb == 0).any():
        raise ValueError("Cannot compute normals for nonfinite triangles or zero-length edges")
    cross = np.cross(a / sa[:, None], b / sb[:, None])
    length = np.linalg.norm(cross, axis=1)
    if not np.isfinite(length).all() or (length == 0).any():
        raise ValueError("Cannot normalize nonfinite or zero-length normals")
    return cross / length[:, None]


def sample_with_normals(mesh, n: int, seed: int):

    import trimesh

    pts, face_idx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return (np.asarray(pts, np.float64), _surface_normals(mesh)[face_idx])


def largest_component(pts, *, pitch: float):

    from scipy import ndimage

    idx = np.floor(pts / pitch).astype(np.int64)
    idx -= idx.min(axis=0)
    grid = np.zeros(tuple(idx.max(axis=0) + 1), bool)
    grid[tuple(idx.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    if n <= 1:
        return np.ones(len(pts), bool), int(n), 1.0
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = int(sizes.argmax())
    return lab[tuple(idx.T)] == keep, int(n), float(sizes[keep] / sizes.sum())


def to_pc_size(pts, nrm, *, seed: int):

    rng = np.random.default_rng(seed)
    n = len(pts)
    if n >= PC_SIZE:
        idx = rng.choice(n, PC_SIZE, replace=False)
        pad = 0.0
    else:
        idx = np.concatenate([np.arange(n), rng.choice(n, PC_SIZE - n, replace=True)])
        pad = (PC_SIZE - n) / PC_SIZE
    return pts[idx], nrm[idx], float(pad)


def _check_frame(obj, union, to_mm: float) -> dict:

    lo, hi = obj.vertices.min(0), obj.vertices.max(0)
    out_of_box = int((np.abs(obj.vertices) > DECODE_BOUND).any(axis=1).sum())
    ulo, uhi = union.vertices.min(0), union.vertices.max(0)
    inter = np.maximum(0.0, np.minimum(hi, uhi) - np.maximum(lo, ulo)).prod()
    ovol = max(float(np.prod(hi - lo)), 1e-12)
    overlap = float(inter / ovol)
    if out_of_box:
        raise ValueError(
            f"Found {out_of_box} vertices outside the decode bounds ±{DECODE_BOUND}. Use the split object in the union frame."
        )
    if overlap < 0.5:
        raise ValueError(f"Object overlap with the union is {overlap:.1%}, below the required 50%")
    return {
        "bbox_min": [float(x) for x in lo],
        "bbox_max": [float(x) for x in hi],
        "extent_mm": float((hi - lo).max() * to_mm),
        "bbox_overlap_with_union": round(overlap, 4),
        "vertices_out_of_decode_box": out_of_box,
    }


def _check_normals(obj, union) -> dict:

    from scipy.spatial import cKDTree

    n = _surface_normals(obj)
    norms = np.linalg.norm(n, axis=1)
    if not np.isfinite(norms).all() or float(np.abs(norms - 1.0).max()) > 1e-3:
        raise ValueError("Expected unit-length finite normals")
    uc = np.asarray(union.triangles_center, np.float64)
    un = np.asarray(union.face_normals, np.float64)
    if len(uc) < 4:
        return {
            "skipped": "Too few union faces to check normal orientation",
            "agree_with_union_ratio": None,
        }
    idx = cKDTree(uc).query(np.asarray(obj.triangles_center, np.float64))[1]
    agree = float((np.einsum("ij,ij->i", n, un[idx]) > 0).mean())
    if agree < 0.5:
        raise ValueError(
            f"Only {agree:.1%} of object normals agree with the union. Check the face winding."
        )
    return {"agree_with_union_ratio": round(agree, 4)}


def _check_scale(obj, union) -> dict:

    if len(obj.faces) < 32:
        raise ValueError("The split object needs at least 32 faces")
    return {
        "faces": int(len(obj.faces)),
        "vertices": int(len(obj.vertices)),
        "area_ratio_to_union": round(float(obj.area / max(union.area, 1e-12)), 4),
    }


def _check_hand(pts, cond_hand_verts, to_mm: float) -> dict:

    from scipy.spatial import cKDTree

    d = cKDTree(np.asarray(cond_hand_verts, np.float64)).query(np.asarray(pts, np.float64))[0] * to_mm
    q = np.percentile(d, [1, 5, 50])
    return {
        "dist_to_cond_hand_mm": {
            "p1": round(float(q[0]), 2),
            "p5": round(float(q[1]), 2),
            "p50": round(float(q[2]), 2),
        }
    }


def prepare(
    object_mesh,
    union_mesh,
    cond_hand_verts,
    *,
    scale_k: float,
    cluster_pitch_mm: float = 0.0,
    seed: int = 20260825,
) -> tuple[np.ndarray, np.ndarray, dict]:

    to_mm = 1000.0 / float(scale_k)
    object_mesh, cleanup = clean_degenerate_faces(object_mesh)
    report = {"checks": {}, "degenerate_cleanup": cleanup}
    report["checks"]["frame"] = _check_frame(object_mesh, union_mesh, to_mm)
    report["checks"]["normals"] = _check_normals(object_mesh, union_mesh)
    report["checks"]["scale"] = _check_scale(object_mesh, union_mesh)

    pts, nrm = sample_with_normals(object_mesh, OVERSAMPLE, seed)

    report["cluster_cleanup"] = {
        "policy": "preserve_all_components",
        "skipped": True,
        "requested_pitch_mm": float(cluster_pitch_mm),
        "dropped_fraction": 0.0,
    }

    report["checks"]["hand"] = _check_hand(pts, cond_hand_verts, to_mm)
    pts, nrm, pad = to_pc_size(pts, nrm, seed=seed)
    report["sampling"] = {
        "oversample": OVERSAMPLE,
        "pc_size": PC_SIZE,
        "seed": seed,
        "resampled_with_replacement_fraction": round(pad, 4),
    }
    return pts, nrm, report


def load_object_mesh(path: str | Path):

    import trimesh

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing split object {p}. Check hoi_reshape.split_object.")
    mesh = trimesh.load(p, process=False)
    faces = getattr(mesh, "faces", None)
    if faces is None or len(faces) == 0:
        raise ValueError(f"Expected a triangular mesh with faces at {p}")
    return mesh
