from __future__ import annotations

import numpy as np
import trimesh

OFFICIAL_FACE_RATIO = 0.005


CONNECTIVITY_KEYS = (
    "faces_largest_frac",
    "faces_second_frac",
    "faces_dropped",
    "volume_valid",
    "volume_total",
    "volume_largest_frac",
    "volume_second_frac",
    "volume_dropped_frac",
)


def _connectivity_metrics(parts, kept_ids: set[int]) -> dict:

    faces = np.array([len(p.faces) for p in parts], dtype=np.float64)
    ftot = float(faces.sum())
    order = np.argsort(-faces)
    out = {
        "faces_largest_frac": float(faces[order[0]] / ftot) if ftot > 0 else 0.0,
        "faces_second_frac": (float(faces[order[1]] / ftot) if len(parts) > 1 and ftot > 0 else 0.0),
        "faces_dropped": int(sum(len(p.faces) for i, p in enumerate(parts) if i not in kept_ids)),
    }
    valid = all(bool(p.is_watertight) for p in parts)
    out["volume_valid"] = valid
    if not valid:
        out.update(
            volume_total=None,
            volume_largest_frac=None,
            volume_second_frac=None,
            volume_dropped_frac=None,
        )
        return out
    vol = np.array([abs(float(p.volume)) for p in parts], dtype=np.float64)
    vtot = float(vol.sum())
    vorder = np.argsort(-vol)
    dropped = float(sum(vol[i] for i in range(len(parts)) if i not in kept_ids))
    out.update(
        volume_total=vtot,
        volume_largest_frac=float(vol[vorder[0]] / vtot) if vtot > 0 else 0.0,
        volume_second_frac=(float(vol[vorder[1]] / vtot) if len(parts) > 1 and vtot > 0 else 0.0),
        volume_dropped_frac=float(dropped / vtot) if vtot > 0 else 0.0,
    )
    return out


def drop_small_components(
    mesh: trimesh.Trimesh, *, face_ratio: float = OFFICIAL_FACE_RATIO
) -> tuple[trimesh.Trimesh, dict]:

    parts = mesh.split(only_watertight=False)
    total = len(mesh.faces)
    stats = {"components_before": len(parts), "faces_before": total}
    if face_ratio <= 0 or len(parts) <= 1:
        stats.update(components_after=len(parts), faces_after=total, dropped=0)
        stats.update(_connectivity_metrics(parts, set(range(len(parts)))))
        return mesh, stats
    kept_ids = {i for i, p in enumerate(parts) if len(p.faces) / total >= face_ratio}
    if not kept_ids:
        kept_ids = {int(max(range(len(parts)), key=lambda i: len(parts[i].faces)))}
    keep = [parts[i] for i in sorted(kept_ids)]
    out = keep[0] if len(keep) == 1 else trimesh.util.concatenate(keep)
    stats.update(
        components_after=len(keep), faces_after=int(len(out.faces)), dropped=len(parts) - len(keep)
    )
    stats.update(_connectivity_metrics(parts, kept_ids))
    return out, stats
