from __future__ import annotations

from pathlib import Path

import numpy as np


class IntakeError(ValueError):
    pass


def _arr(z, *names):
    for n in names:
        if n in z.files:
            return np.asarray(z[n])
    raise IntakeError(f"Expected one of {names!r} in the NPZ file, found {list(z.files)}")


def load_case(
    union_npz: Path,
    field_npz: Path,
    *,
    threshold: float = 0.0,
    margin: float = 0.0,
    probability_threshold: float | None = None,
    largest_hand_component: bool = False,
) -> dict:

    union_npz, field_npz = Path(union_npz), Path(field_npz)
    for p in (union_npz, field_npz):
        if not p.is_file():
            raise IntakeError(f"Missing file {p}")
    U = np.load(union_npz, allow_pickle=False)
    Z = np.load(field_npz, allow_pickle=False)

    V = np.asarray(_arr(Z, "vertices"), np.float64)
    F = np.asarray(_arr(Z, "faces"), np.int64)
    field = np.asarray(_arr(Z, "vertex_field"), np.float64).reshape(-1)

    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 100 or not np.isfinite(V).all():
        raise IntakeError(f"Expected at least 100 finite XYZ vertices, received {V.shape}")
    if F.ndim != 2 or F.shape[1] != 3 or len(F) < 100:
        raise IntakeError(f"Expected at least 100 triangular faces, received {F.shape}")
    if F.min() < 0 or F.max() >= len(V):
        raise IntakeError("A triangle index is outside the vertex array")

    Vu = np.asarray(_arr(U, "V"), np.float64)
    Fu = np.asarray(_arr(U, "F"), np.int64)
    if Vu.shape != V.shape or not np.allclose(Vu, V, atol=1e-6):
        raise IntakeError(
            "Vertex arrays in union.npz and field.npz must match in shape, order and position"
        )
    if Fu.shape != F.shape or not np.array_equal(Fu, F):
        raise IntakeError("Face arrays in union.npz and field.npz must be identical")
    if len(field) != len(V):
        raise IntakeError(
            f"Expected one field value per vertex, got {len(field)} values for {len(V)} vertices"
        )
    if not np.isfinite(field).all():
        raise IntakeError("The vertex field contains NaN or infinity")

    scale_k = float(np.asarray(_arr(U, "scale_k")).reshape(-1)[0])
    if not np.isfinite(scale_k) or scale_k <= 0:
        raise IntakeError(f"Expected a positive finite scale_k, received {scale_k}")
    mm = 1000.0 / scale_k

    cond = np.asarray(_arr(U, "cond_hand"), np.float64)
    if cond.ndim != 2 or cond.shape[1] != 3 or len(cond) < 778:
        raise IntakeError("Expected at least 778 XYZ points in the conditioning hand")
    cond = cond[:778]
    if not np.isfinite(cond).all():
        raise IntakeError("The conditioning hand contains NaN or infinity")

    if margin < 0:
        raise IntakeError("The uncertainty margin must be nonnegative")
    if probability_threshold is not None:
        if not np.isfinite(probability_threshold) or not 0 < probability_threshold < 1:
            raise IntakeError("Invalid independent hand probability threshold")
        if margin != 0:
            raise IntakeError("Probability-based hand fitting must not add a field margin")
        if "vertex_probability" not in Z.files:
            raise IntakeError(
                "Missing vertex_probability; regenerate hoi_split instead of inferring a threshold"
            )
        probability = np.asarray(Z["vertex_probability"], np.float64).reshape(-1)
        if (
            probability.shape != field.shape
            or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))
        ):
            raise IntakeError("Invalid vertex_probability")
        hand = probability >= probability_threshold
        obj = ~hand
        uncertain = np.zeros_like(hand)
    else:
        hand = field >= threshold + margin
        obj = field <= threshold - margin
        uncertain = ~(hand | obj)
    component_labels = None
    removed_hand_vertices = 0
    total_components = 0
    if largest_hand_component:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        tri = F[np.all(hand[F], axis=1)]
        if len(tri):
            edges = np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
            graph = coo_matrix(
                (np.ones(len(edges), np.uint8), (edges[:, 0], edges[:, 1])), shape=(len(V), len(V))
            )
            graph = graph + graph.T
            ncomp, labels = connected_components(graph.tocsr(), directed=False)
            sizes = np.bincount(labels[hand], minlength=ncomp)
            largest = int(np.argmax(sizes))
            total_components = int(np.count_nonzero(sizes))
            old_count = int(hand.sum())
            hand &= labels == largest
            removed_hand_vertices = old_count - int(hand.sum())
            component_labels = labels
            obj = ~hand
            uncertain = np.zeros_like(hand)
        else:
            raise IntakeError(
                "largest_hand_component requested, but hand vertices contain no complete mesh face"
            )
    if int(hand.sum()) < 500:
        raise IntakeError(
            f"Only {int(hand.sum())} vertices meet the hand threshold, at least 500 are required"
        )

    from scipy.spatial import cKDTree

    diag = float(np.linalg.norm((cond.max(0) - cond.min(0)) * mm))
    d_cond = cKDTree(V).query(cond)[0] * mm
    d_hand = cKDTree(cond).query(V[hand])[0] * mm
    d_obj = cKDTree(cond).query(V[obj])[0] * mm if obj.any() else np.array([np.nan])
    report = dict(
        vertices=int(len(V)),
        faces=int(len(F)),
        mm_per_unit=round(mm, 3),
        threshold=float(threshold),
        margin=float(margin),
        hand_vertices=int(hand.sum()),
        object_vertices=int(obj.sum()),
        uncertain_vertices=int(uncertain.sum()),
        hand_fraction=round(float(hand.mean()), 4),
        uncertain_fraction=round(float(uncertain.mean()), 4),
        field_range=[round(float(field.min()), 4), round(float(field.max()), 4)],
        cond_hand_bbox_diagonal_mm=round(diag, 1),
        cond_hand_to_union_mm=dict(
            median=round(float(np.median(d_cond)), 2), p90=round(float(np.percentile(d_cond, 90)), 2)
        ),
        hand_points_to_cond_mm=round(float(np.median(d_hand)), 2),
        object_points_to_cond_mm=round(float(np.nanmedian(d_obj)), 2),
    )

    warn = []
    if not 80.0 <= diag <= 400.0:
        warn.append("The diagonal of the hand bounding box is outside the expected 80–400 mm range")
    if float(np.median(d_cond)) > 40.0:
        warn.append(
            "The median distance from the conditioning hand exceeds 40 mm. Check mesh units and registration."
        )
    if obj.any() and float(np.median(d_hand)) >= float(np.nanmedian(d_obj)):
        warn.append("Check the hand and object labels in the vertex field")
    report["selection_source"] = (
        "vertex_probability" if probability_threshold is not None else "vertex_field"
    )
    report["fit_hand_probability_threshold"] = probability_threshold
    report["margin_applied"] = 0.0 if probability_threshold is not None else margin
    report["warnings"] = warn
    report["largest_hand_component"] = bool(largest_hand_component)
    report["hand_components_removed_vertices"] = int(removed_hand_vertices)
    if component_labels is not None:
        report["hand_components_total"] = int(total_components)
    return dict(
        V=V,
        F=F,
        field=field,
        hand=hand,
        object=obj,
        uncertain=uncertain,
        cond=cond,
        mm_per_unit=mm,
        scale_k=scale_k,
        report=report,
    )


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:

    import trimesh

    me = trimesh.Trimesh(
        vertices=np.asarray(V, np.float64), faces=np.asarray(F, np.int64), process=False
    )
    return np.asarray(me.vertex_normals, np.float64)
