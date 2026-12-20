from pathlib import Path
import numpy as np
import trimesh


def load_mesh(path):
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            v, f = np.asarray(z["V"], np.float64), np.asarray(z["F"])
    elif path.suffix.lower() in (".ply", ".obj"):
        mesh = trimesh.load(path, force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("Expected a triangle mesh; point clouds are unsupported")
        v, f = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces)
    else:
        raise ValueError("Expected a .npz (V/F), .ply or .obj triangle mesh")
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0 or not np.isfinite(v).all():
        raise ValueError("Mesh needs finite [N,3] vertices")
    if f.ndim != 2 or f.shape[1] != 3 or len(f) == 0 or f.dtype.kind not in "iu":
        raise ValueError("Mesh needs integer [M,3] triangle indices; point clouds are unsupported")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("Face index outside the vertex array")
    f = f.astype(np.int64)
    tri = v[f]
    if np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() <= 0:
        raise ValueError("Mesh has no positive-area surface")
    return v, f


def split_surface(vertices, faces, values):

    v, f = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    z = np.asarray(values, np.float64).reshape(-1).copy()
    if len(z) != len(v) or not np.isfinite(z).all():
        raise ValueError("Expected one finite field value per vertex")
    zero = z == 0
    epsilon = max(float(np.abs(z).max()), 1.0) * 1e-8
    z[zero] = epsilon
    sign = z >= 0
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.unique(np.sort(edges[sign[edges[:, 0]] != sign[edges[:, 1]]], axis=1), axis=0)
    weight = z[edges[:, 0]] / (z[edges[:, 0]] - z[edges[:, 1]])
    roots = v[edges[:, 0]] + (v[edges[:, 1]] - v[edges[:, 0]]) * weight[:, None]
    merged = np.concatenate([v, roots])
    ids = {tuple(e): len(v) + i for i, e in enumerate(edges)}
    sides = [[], []]
    for face in f:
        for side in (0, 1):
            polygon = []
            for j in range(3):
                a, b = int(face[j]), int(face[(j + 1) % 3])
                if sign[a] == side:
                    polygon.append(a)
                if sign[a] != sign[b]:
                    polygon.append(ids[tuple(sorted((a, b)))])
            if len(polygon) >= 3:
                start = int(np.argmin(polygon))
                polygon = polygon[start:] + polygon[:start]
                sides[side].extend(
                    [[polygon[0], polygon[j], polygon[j + 1]] for j in range(1, len(polygon) - 1)]
                )
    return dict(
        vertices=merged,
        hand_faces=np.asarray(sides[1], np.int64).reshape(-1, 3),
        object_faces=np.asarray(sides[0], np.int64).reshape(-1, 3),
        zero_values_perturbed=int(zero.sum()),
        zero_tie_epsilon=epsilon if zero.any() else 0.0,
    )


def export_mesh(path, vertices, faces):
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.remove_unreferenced_vertices()
    mesh.export(path)
    return dict(vertices=len(mesh.vertices), faces=len(mesh.faces), area=float(mesh.area))
