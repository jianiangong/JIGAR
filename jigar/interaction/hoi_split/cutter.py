from __future__ import annotations
import itertools
import numpy as np
import trimesh

EDGES = np.asarray(list(itertools.combinations(range(4), 2)))


def boundary_faces(vertices, tets):
    faces = np.concatenate(
        [tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]]
    )
    opposite = np.concatenate([tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]])
    xyz = vertices[faces]
    inward = (
        np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]) * (vertices[opposite] - xyz[:, 0])
    ).sum(1) > 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    _, first, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    if (counts > 2).any():
        raise ValueError("Nonmanifold tetrahedral complex")
    return faces[first[counts == 1]]


def tetrahedralize(vertices, faces, max_volume=None):
    import tetgen

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
        raise ValueError(
            "Input must be a closed, consistently outward-oriented volume; no automatic repair"
        )
    tet = tetgen.TetGen(np.asarray(vertices, np.float64), np.asarray(faces, np.int32))
    switches = "pq1.4YQ" + (f"a{max_volume:.12f}" if max_volume else "")
    result = tet.tetrahedralize(switches=switches)
    v, t = np.asarray(result[0], np.float64), np.asarray(result[1], np.int64)
    outer = boundary_faces(v, t)

    from scipy.spatial import cKDTree

    distance, mapping = cKDTree(np.asarray(vertices)).query(v[np.unique(outer)])
    if distance.max(initial=0) > 1e-9 * max(np.ptp(vertices, axis=0).max(), 1):
        raise ValueError("TetGen changed the input boundary")
    all_map = np.full(len(v), -1, np.int64)
    all_map[np.unique(outer)] = mapping
    input_set = {tuple(f) for f in np.sort(np.asarray(faces), axis=1)}
    output_set = {tuple(f) for f in np.sort(all_map[outer], axis=1)}
    if input_set != output_set:
        raise ValueError("Tetrahedral domain does not preserve every input boundary face")
    domain = trimesh.Trimesh(v, outer, process=False)
    if abs(domain.volume - mesh.volume) > 1e-8 * abs(mesh.volume):
        raise ValueError("Tetrahedralization changed domain volume (e.g. unmarked cavity)")
    return v, t


def cut(vertices, tets, values):
    v, t = np.asarray(vertices, np.float64), np.asarray(tets, np.int64)
    z = np.asarray(values, np.float64).reshape(-1).copy()
    if len(z) != len(v) or not np.isfinite(z).all():
        raise ValueError("Expected one finite field value per tetrahedral vertex")

    zero = z == 0
    tie_epsilon = max(float(np.max(np.abs(z))), 1.0) * 1e-8
    z[zero] = tie_epsilon
    signs = z >= 0
    mixed = t[(signs[t].sum(1) > 0) & (signs[t].sum(1) < 4)]
    edges = mixed[:, EDGES].reshape(-1, 2)
    edges = np.unique(np.sort(edges[signs[edges[:, 0]] != signs[edges[:, 1]]], axis=1), axis=0)
    weight = z[edges[:, 0]] / (z[edges[:, 0]] - z[edges[:, 1]])
    roots = v[edges[:, 0]] + (v[edges[:, 1]] - v[edges[:, 0]]) * weight[:, None]
    all_v = np.concatenate([v, roots])
    root_id = {tuple(e): len(v) + i for i, e in enumerate(edges)}

    def cross(a, b):
        return root_id[tuple(sorted((int(a), int(b))))]

    def triangulate(poly):

        start = int(np.argmin(poly))
        poly = poly[start:] + poly[:start]
        return [[poly[0], poly[j], poly[j + 1]] for j in range(1, len(poly) - 1)]

    interface = []
    for cell in mixed:
        pos, neg = sorted(cell[signs[cell]].tolist()), sorted(cell[~signs[cell]].tolist())
        if len(pos) == 1:
            polygon = [cross(pos[0], n) for n in neg]
        elif len(neg) == 1:
            polygon = [cross(p, neg[0]) for p in pos]
        else:
            polygon = [
                cross(pos[0], neg[0]),
                cross(pos[0], neg[1]),
                cross(pos[1], neg[1]),
                cross(pos[1], neg[0]),
            ]
        for face in triangulate(polygon):
            xyz = all_v[face]
            if np.dot(np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0]), v[pos[0]] - xyz[0]) > 0:
                face = face[::-1]
            interface.append(face)
    interface = np.asarray(interface, np.int64).reshape(-1, 3)
    outer = boundary_faces(v, t)
    sides = [[], []]
    for face in outer:
        for side in (0, 1):
            polygon = []
            for j in range(3):
                a, b = int(face[j]), int(face[(j + 1) % 3])
                if signs[a] == side:
                    polygon.append(a)
                if signs[a] != signs[b]:
                    polygon.append(cross(a, b))
            if len(polygon) >= 3:
                sides[side].extend(triangulate(polygon))
    object_outer, hand_outer = [np.asarray(s, np.int64).reshape(-1, 3) for s in sides]
    hand_faces = np.concatenate([hand_outer, interface])
    object_faces = np.concatenate([object_outer, interface[:, ::-1]])
    hand, obj = [trimesh.Trimesh(all_v, f, process=False) for f in (hand_faces, object_faces)]
    domain = trimesh.Trimesh(v, outer, process=False)
    volume_error = abs(hand.volume + obj.volume - domain.volume) / max(abs(domain.volume), 1e-20)
    qa = dict(
        domain_volume=float(domain.volume),
        hand_volume=float(hand.volume),
        object_volume=float(obj.volume),
        relative_volume_closure_error=float(volume_error),
        hand_watertight=bool(hand.is_watertight) if len(hand_faces) else None,
        object_watertight=bool(obj.is_watertight) if len(object_faces) else None,
        hand_winding_consistent=bool(hand.is_winding_consistent),
        object_winding_consistent=bool(obj.is_winding_consistent),
        shared_interface_triangles=len(interface),
        shared_interface_max_gap=0.0,
        tets=len(t),
        mixed_tets=len(mixed),
        zero_values_perturbed=int(zero.sum()),
        zero_tie_epsilon=tie_epsilon if zero.any() else 0.0,
        guarantee="Disjoint halfspaces of each input tetrahedron; identical interface indices with opposite orientation",
    )
    if volume_error > 1e-8 or any(
        qa[k] is False
        for k in (
            "hand_watertight",
            "object_watertight",
            "hand_winding_consistent",
            "object_winding_consistent",
        )
    ):
        raise ValueError(f"Cut failed geometry checks: {qa}")
    return dict(
        vertices=all_v,
        hand_faces=hand_faces,
        object_faces=object_faces,
        interface_faces=interface,
        hand_outer_faces=hand_outer,
        object_outer_faces=object_outer,
        qa=qa,
    )
