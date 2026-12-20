import fcntl
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import trimesh
from ...pipeline.io import sha, write_json
from .mesh import load_mesh, split_surface, export_mesh
from .settings import PROFILE
from ...project_weights import FILES as WEIGHT_FILES

FILES = (
    "hand.ply",
    "object.ply",
    "surface.ply",
    "field.npz",
    "surface_partition.npz",
    "hand_closed.ply",
    "object_closed.ply",
    "partition.npz",
    "metadata.json",
)


def load_domain(path, vertices, faces):
    from scipy.spatial import cKDTree
    from .cutter import boundary_faces

    with np.load(path, allow_pickle=False) as z:
        v, t = np.asarray(z["vertices"], np.float64), np.asarray(z["tets"], np.int64)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not np.isfinite(v).all()
        or t.ndim != 2
        or t.shape[1] != 4
        or not len(t)
        or t.min() < 0
        or t.max() >= len(v)
    ):
        raise ValueError("Invalid tetrahedral domain")
    outer = boundary_faces(v, t)
    used = np.unique(outer)
    distance, mapping = cKDTree(vertices).query(v[used])
    if distance.max() > 1e-9 * max(np.ptp(vertices, axis=0).max(), 1):
        raise ValueError("Tetrahedral domain changes input boundary positions")
    lookup = np.full(len(v), -1, np.int64)
    lookup[used] = mapping
    if {tuple(f) for f in np.sort(lookup[outer], axis=1)} != {tuple(f) for f in np.sort(faces, axis=1)}:
        raise ValueError("Tetrahedral domain must preserve every input boundary triangle")
    original = trimesh.Trimesh(vertices, faces, process=False)
    volume = trimesh.Trimesh(v, outer, process=False).volume
    if original.volume <= 0 or abs(volume - original.volume) > 1e-8 * abs(original.volume):
        raise ValueError("Tetrahedral domain changes input volume")
    return v, t


def split_file(
    predictor,
    input_path,
    output_dir,
    *,
    case_id,
    closed=False,
    overwrite=False,
    tet_domain=None,
    threshold=0.65,
):
    from .settings import validate_threshold

    threshold = validate_threshold(threshold)
    source, out = Path(input_path).resolve(), Path(output_dir).resolve()
    if not case_id:
        raise ValueError("A stable case_id is required for reproducible surface sampling")
    if source in {out / name for name in FILES}:
        raise ValueError("Output would overwrite the input mesh")
    if tet_domain and not closed:
        raise ValueError("tet_domain requires closed=True")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".hoi_split.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not overwrite and any((out / name).exists() for name in FILES):
            raise FileExistsError(f"Output already contains split artifacts: {out}; use --overwrite")
        started = time.perf_counter()
        v, f = load_mesh(source)
        prepared = predictor.prepare(v, f, str(case_id))
        if closed:
            from .cutter import tetrahedralize, cut

            tv, tt = load_domain(tet_domain, v, f) if tet_domain else tetrahedralize(v, f)
            query = np.concatenate([v, tv])
        else:
            query = v
        field, logits, timing = predictor.predict(prepared, query)
        probability = field + 0.5
        field = field + (0.5 - threshold)
        z = field[: len(v)]
        surface = split_surface(v, f, z)
        report = dict(
            model=predictor.profile["model"],
            checkpoint_sha256=WEIGHT_FILES["split.safetensors"]["sha256"],
            inference_profile_sha256=sha(PROFILE),
            case_id=str(case_id),
            input=str(source),
            input_sha256=sha(source),
            input_vertices=len(v),
            input_faces=len(f),
            input_points=16384,
            normalization="centroid_radius_v2",
            inference_mode="fixed_four_probability_mean",
            threshold=threshold,
            output_frame="same as input; no output recentering, scaling or registration",
            outer_surface="original triangles split at piecewise-linear field zeros; no caps",
            ply_precision="PLY uses float32; authoritative partition arrays preserve float64 coordinates",
            closed=bool(closed),
            timings=timing,
        )
        with tempfile.TemporaryDirectory(prefix=".split-", dir=out) as tmp:
            work = Path(tmp)
            report["surface_meshes"] = {
                kind: export_mesh(work / f"{kind}.ply", surface["vertices"], surface[f"{kind}_faces"])
                for kind in ("hand", "object")
            }
            original_area = float(trimesh.Trimesh(v, f, process=False).area)
            sum_area = sum(m["area"] for m in report["surface_meshes"].values())
            report["surface_area_relative_error"] = abs(sum_area - original_area) / max(
                original_area, 1e-30
            )
            if report["surface_area_relative_error"] > 1e-8:
                raise ValueError("Surface partition changed the input surface area")
            report["empty_classes"] = [k for k, m in report["surface_meshes"].items() if m["faces"] == 0]
            colors = np.where(z[:, None] >= 0, [255, 115, 30, 255], [38, 161, 217, 255]).astype(np.uint8)
            trimesh.Trimesh(v, f, vertex_colors=colors, process=False).export(work / "surface.ply")
            np.savez_compressed(work / "surface_partition.npz", **surface)
            np.savez_compressed(
                work / "field.npz",
                vertices=v,
                faces=f,
                vertex_field=z,
                vertex_probability=probability[: len(v)],
                view_logit=logits[:, : len(v)],
                normalization_center=prepared["center"],
                normalization_scale=prepared["scale"],
            )
            if closed:
                result = cut(tv, tt, field[len(v) :])
                report["closed_meshes"] = {
                    kind: export_mesh(
                        work / f"{kind}_closed.ply", result["vertices"], result[f"{kind}_faces"]
                    )
                    for kind in ("hand", "object")
                }
                report["cut"] = result["qa"]
                np.savez_compressed(
                    work / "partition.npz", **{k: a for k, a in result.items() if k != "qa"}
                )
                if tet_domain:
                    report["tet_domain_sha256"] = sha(Path(tet_domain))
            report["seconds"] = time.perf_counter() - started
            report["artifacts"] = {p.name: sha(p) for p in sorted(work.iterdir())}
            write_json(work / "metadata.json", report)

            for path in sorted(work.iterdir(), key=lambda p: p.name == "metadata.json"):
                os.replace(path, out / path.name)
            if not closed:
                for name in ("hand_closed.ply", "object_closed.ply", "partition.npz"):
                    (out / name).unlink(missing_ok=True)
        return report
