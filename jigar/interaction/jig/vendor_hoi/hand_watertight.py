from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from .hcca_constants import EXPECTED_WRIST_BOUNDARY_EDGES


@dataclass(frozen=True)
class MeshTopologyReport:
    vertices: int
    faces: int
    unique_edges: int
    boundary_edges: int
    nonmanifold_edges: int
    winding_consistent: bool
    signed_volume: float
    watertight: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_arrays(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must have shape [V,3], got {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces must have shape [F,3], got {faces.shape}")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("vertices contain non-finite values")
    if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("faces reference invalid vertex indices")
    if (
        np.any(faces[:, 0] == faces[:, 1])
        or np.any(faces[:, 1] == faces[:, 2])
        or np.any(faces[:, 2] == faces[:, 0])
    ):
        raise ValueError("faces contain repeated vertex indices")
    return vertices, faces


def _edge_records(faces: np.ndarray):
    records: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for face in faces:
        a, b, c = (int(value) for value in face)
        for start, end in ((a, b), (b, c), (c, a)):
            records[tuple(sorted((start, end)))].append((start, end))
    return records


def signed_mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    triangles = vertices[faces]
    return float(
        np.einsum(
            "ij,ij->i",
            triangles[:, 0],
            np.cross(triangles[:, 1], triangles[:, 2]),
        ).sum()
        / 6.0
    )


def topology_report(vertices: np.ndarray, faces: np.ndarray) -> MeshTopologyReport:
    vertices, faces = _validate_arrays(vertices, faces)
    records = _edge_records(faces)
    boundary = sum(len(directions) == 1 for directions in records.values())
    nonmanifold = sum(len(directions) > 2 for directions in records.values())
    winding_consistent = True
    for directions in records.values():
        if len(directions) != 2:
            if len(directions) > 2:
                winding_consistent = False
            continue
        first, second = directions
        if first != (second[1], second[0]):
            winding_consistent = False
    return MeshTopologyReport(
        vertices=len(vertices),
        faces=len(faces),
        unique_edges=len(records),
        boundary_edges=int(boundary),
        nonmanifold_edges=int(nonmanifold),
        winding_consistent=bool(winding_consistent),
        signed_volume=signed_mesh_volume(vertices, faces),
        watertight=boundary == 0 and nonmanifold == 0,
    )


def find_oriented_boundary_loops(faces: np.ndarray) -> list[list[tuple[int, int]]]:
    faces = np.asarray(faces, dtype=np.int64)
    records = _edge_records(faces)
    nonmanifold = [edge for edge, directions in records.items() if len(directions) > 2]
    if nonmanifold:
        raise ValueError(f"mesh has {len(nonmanifold)} non-manifold edges")
    boundary_directions = [directions[0] for directions in records.values() if len(directions) == 1]
    if not boundary_directions:
        return []

    next_by_start: dict[int, int] = {}
    incoming: dict[int, int] = {}
    for start, end in boundary_directions:
        if start in next_by_start:
            raise ValueError(f"boundary vertex {start} has multiple outgoing edges")
        if end in incoming:
            raise ValueError(f"boundary vertex {end} has multiple incoming edges")
        next_by_start[start] = end
        incoming[end] = start
    if set(next_by_start) != set(incoming):
        raise ValueError("boundary edges do not form closed oriented loops")

    loops: list[list[tuple[int, int]]] = []
    while next_by_start:
        start = next(iter(next_by_start))
        current = start
        edges: list[tuple[int, int]] = []
        while current in next_by_start:
            nxt = next_by_start.pop(current)
            edges.append((current, nxt))
            current = nxt
            if current == start:
                break
        if current != start:
            raise ValueError("open boundary chain encountered")
        loops.append(edges)
    return loops


def validate_closed_triangle_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    require_positive_volume: bool = True,
    volume_eps: float = 1e-12,
) -> MeshTopologyReport:
    report = topology_report(vertices, faces)
    if not report.watertight:
        raise ValueError(
            f"mesh is not watertight: boundary_edges={report.boundary_edges}, "
            f"nonmanifold_edges={report.nonmanifold_edges}"
        )
    if not report.winding_consistent:
        raise ValueError("mesh face winding is inconsistent")
    if abs(report.signed_volume) <= volume_eps:
        raise ValueError(f"mesh signed volume is degenerate: {report.signed_volume}")
    if require_positive_volume and report.signed_volume < 0:
        raise ValueError(f"mesh has inward orientation: volume={report.signed_volume}")
    return report


def cap_mano_wrist(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    expected_boundary_edges: int = EXPECTED_WRIST_BOUNDARY_EDGES,
    orient_outward: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:

    vertices, faces = _validate_arrays(vertices, faces)
    before = topology_report(vertices, faces)
    loops = find_oriented_boundary_loops(faces)
    if not loops:
        output_faces = faces.copy()
        if orient_outward and signed_mesh_volume(vertices, output_faces) < 0:
            output_faces = output_faces[:, [0, 2, 1]]
        after = validate_closed_triangle_mesh(vertices, output_faces)
        return (
            vertices.copy(),
            output_faces,
            np.zeros(len(output_faces), dtype=bool),
            {
                "already_closed": True,
                "added_vertices": 0,
                "added_faces": 0,
                "before": before.to_dict(),
                "after": after.to_dict(),
                "loops": [],
            },
        )
    if len(loops) != 1:
        raise ValueError(f"expected one MANO wrist loop, found {len(loops)}")
    loop = loops[0]
    if expected_boundary_edges and len(loop) != expected_boundary_edges:
        raise ValueError(f"expected {expected_boundary_edges} wrist boundary edges, found {len(loop)}")

    loop_vertices = np.asarray([start for start, _ in loop], dtype=np.int64)
    center = vertices[loop_vertices].mean(axis=0)
    center_index = len(vertices)
    output_vertices = np.concatenate([vertices, center[None]], axis=0)
    cap_faces = np.asarray([[end, start, center_index] for start, end in loop], dtype=np.int64)
    output_faces = np.concatenate([faces, cap_faces], axis=0)
    cap_mask = np.zeros(len(output_faces), dtype=bool)
    cap_mask[len(faces) :] = True

    flipped = False
    if orient_outward and signed_mesh_volume(output_vertices, output_faces) < 0:
        output_faces = output_faces[:, [0, 2, 1]]
        flipped = True
    after = validate_closed_triangle_mesh(output_vertices, output_faces)
    metadata = {
        "already_closed": False,
        "added_vertices": 1,
        "added_faces": len(cap_faces),
        "center_vertex": center_index,
        "loop_vertices": loop_vertices.tolist(),
        "boundary_edges": [[int(a), int(b)] for a, b in loop],
        "flipped_all_faces": flipped,
        "before": before.to_dict(),
        "after": after.to_dict(),
    }
    return output_vertices, output_faces, cap_mask, metadata
