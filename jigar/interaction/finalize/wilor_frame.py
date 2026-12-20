from pathlib import Path
import numpy as np
import trimesh
from ...pipeline.io import read_json, write_json, sha


def output_frame(cfg):

    frame = (cfg or {}).get("hoi_finalize", {}).get("output_frame", "hoi_aligned")
    if frame not in ("hoi_aligned", "wilor"):
        raise ValueError("Invalid hoi_finalize.output_frame")
    return frame


def apply(vertices, matrix):
    return np.asarray(vertices, np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def recover_similarity(source, target):
    x = np.asarray(source, np.float64)
    y = np.asarray(target, np.float64)
    if x.shape != (778, 3) or y.shape != x.shape or not np.isfinite([x, y]).all():
        raise ValueError("Expected 778 finite ordered hand vertices")
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    if np.linalg.matrix_rank(xc) < 3:
        raise ValueError("Degenerate conditional hand")
    u, d, vt = np.linalg.svd(yc.T @ xc / len(x))
    sign = np.eye(3)
    sign[-1, -1] = 1 if np.linalg.det(u @ vt) > 0 else -1
    rot = u @ sign @ vt
    s = float(np.sum(d * np.diag(sign)) / np.mean(np.sum(xc * xc, axis=1)))
    if not np.isfinite(s) or s <= 0:
        raise ValueError("Invalid fit scale")
    T = np.eye(4)
    T[:3, :3] = s * rot
    T[:3, 3] = y.mean(0) - T[:3, :3] @ x.mean(0)
    if np.max(np.linalg.norm(apply(x, T) - y, axis=1)) > 1e-5:
        raise ValueError("Fitted hand is not a rigid similarity of the condition hand")
    return T, s


def convert(staging, root, hand_metadata):
    staging = Path(staging)
    root = Path(root)
    if hand_metadata.get("mode") != "rigid":
        raise ValueError(
            "WiLoR inverse export requires rigid hoi_fit; full fitting is not invertible. Select hoi_finalize.output_frame=hoi_aligned for full mode."
        )
    with np.load(root / "hoi_reconstruct/union.npz", allow_pickle=False) as z:
        cond = z["cond_hand"][:778].astype(np.float64)
    with np.load(root / "hoi_reconstruct/frame.npz", allow_pickle=False) as z:
        A = z["condition_aligned_to_cam"].astype(np.float64)
        C = z["condition_cam_to_aligned"].astype(np.float64)
    if (
        A.shape != (4, 4)
        or C.shape != (4, 4)
        or not np.isfinite([A, C]).all()
        or not np.allclose(A @ C, np.eye(4), atol=2e-5)
    ):
        raise ValueError("Invalid/inconsistent HOI frame transforms")
    ref = np.array(
        [
            [float(t) for t in line.split()[1:4]]
            for line in (root / "wilor/selected_hand.obj").read_text().splitlines()
            if line.startswith("v ")
        ]
    )
    if ref.shape != (778, 3) or not np.isfinite(ref).all():
        raise ValueError("Invalid original WiLoR hand")
    names = ["hand.ply", "hand_standard.ply", "hand_stage2.ply", "object.ply"]
    meshes = {n: trimesh.load(staging / n, process=False) for n in names}
    S, scale = recover_similarity(cond, meshes["hand.ply"].vertices)
    T = A @ np.linalg.inv(S)
    if np.linalg.det(T[:3, :3]) <= 0:
        raise ValueError("Inverse export cannot reflect the hand")
    frame_error = float(np.max(np.linalg.norm(apply(cond, A) - ref, axis=1)))
    error = float(np.max(np.linalg.norm(apply(meshes["hand.ply"].vertices, T) - ref, axis=1)))
    if max(error, frame_error) > 1e-5:
        raise ValueError("Restored hand does not match original WiLoR vertices")
    for name, mesh in meshes.items():
        before = np.asarray(mesh.vertices).copy()
        faces = mesh.faces.copy()
        mesh.apply_transform(T)
        if not np.isfinite(mesh.vertices).all() or not np.array_equal(mesh.faces, faces):
            raise ValueError("Invalid transformed mesh")
        mesh.export(staging / name)
        saved = trimesh.load(staging / name, process=False)
        if (
            not np.array_equal(saved.faces, faces)
            or np.max(np.linalg.norm(saved.vertices - apply(before, T), axis=1)) > 1e-5
        ):
            raise ValueError("Mesh serialization failed inverse-transform validation")
    saved_hand = trimesh.load(staging / "hand.ply", process=False)
    saved_error = float(np.max(np.linalg.norm(saved_hand.vertices - ref, axis=1)))
    if saved_error > 1e-5:
        raise ValueError("Exported hand exceeds WiLoR round-trip tolerance")
    with np.load(staging / "hand_fit.npz", allow_pickle=False) as z:
        payload = {k: z[k].copy() for k in z.files}
    for key, name in [
        ("v", "hand.ply"),
        ("v_std", "hand_standard.ply"),
        ("v_stage2", "hand_stage2.ply"),
    ]:
        transformed = apply(payload[key], T)
        if (
            np.max(
                np.linalg.norm(
                    transformed - trimesh.load(staging / name, process=False).vertices, axis=1
                )
            )
            > 1e-5
        ):
            raise ValueError("Hand NPZ/PLY disagree")
        payload[key] = transformed.astype(np.float32)
    payload["source_scale_k"] = payload["scale_k"]
    payload["scale_k"] = np.float32(1)
    payload["coordinate_frame"] = np.asarray("wilor_opengl_camera")
    payload["units"] = np.asarray("meters")
    np.savez_compressed(staging / "hand_fit.npz", **payload)
    obj = trimesh.load(staging / "object.ply", process=False)

    np.savez_compressed(
        staging / "object.npz",
        V=np.asarray(obj.vertices, np.float32),
        F=np.asarray(obj.faces, np.int32),
        scale_k=np.float32(1),
        coordinate_frame=np.asarray("wilor_opengl_camera"),
        units=np.asarray("meters"),
    )
    np.savez(
        staging / "transforms.npz",
        condition_to_fitted=S,
        fitted_to_condition=np.linalg.inv(S),
        condition_aligned_to_wilor=A,
        final_to_wilor=T,
        wilor_to_final=np.linalg.inv(T),
    )
    metadata = read_json(staging / "metadata.json")
    metadata.update(
        schema_version=2,
        output_frame="wilor",
        coordinates="WiLoR selected_hand.obj OpenGL camera frame: +X right, +Y up; camera looks along -Z.",
        axes=dict(x="right", y="up", z="toward viewer"),
        units="meters",
        source_scale_k=metadata["scale_k"],
        scale_k=1.0,
        mm_per_unit=1000.0,
        frame_file="transforms.npz",
        source_frame_file="frame.npz",
        object="Hand and selected object share the same inverse similarity transform; object_source records reshape versus split.",
        inverse_export=dict(
            formula="x_wilor = condition_aligned_to_wilor @ inverse(condition_to_fitted) @ x_HOI (homogeneous columns)",
            method="positive-scale proper-rotation least squares on 778 ordered hand vertices, not rounded report parameters",
            fit_scale=scale,
            max_frame_error_m=frame_error,
            max_hand_error_m=saved_error,
            uses_gt=False,
        ),
        npz_notes="hand_fit.npz v/v_std/v_stage2 and object.npz V are in meters in the exported frame. Model latent stays in upstream hoi_reshape/object.npz. frame.npz is the original HOI reconstruction frame, not the final mesh frame.",
    )
    metadata["hand_variants"] = {
        name: "Original conditional WiLoR hand restored by inverse similarity; all three rigid hand variants coincide."
        for name in ("hand.ply", "hand_standard.ply", "hand_stage2.ply")
    }
    metadata["files"]["transforms.npz"] = dict(
        source="derived from HOI frame and fitted/conditional hands"
    )
    for name, entry in metadata["files"].items():
        entry["sha256"] = sha(staging / name)
        if name in names or name in ("object.npz", "hand_fit.npz"):
            entry["operation"] = "shared inverse fit + aligned-to-WiLoR transform"
    write_json(staging / "metadata.json", metadata)
