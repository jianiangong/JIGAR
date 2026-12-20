from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .vendor_hoi.frame import (
    CropTransform,
    build_aligned_frame,
    compute_palm_anchor,
    compute_symmetric_crop,
    fit_weak_perspective_scale,
    project_hunyuan_pinhole,
)
from .vendor_hoi.hcca_constants import (
    DEFAULT_CROP_PADDING_RATIO,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_PALM_JOINT_IDS,
    FRAME_VERSION,
)

FRAME_ETA = 0.3834996622105354
COORD_CONVENTION = "hunyuan_x_right_y_up_z_backward"


def intrinsics_px_from_wilor_cam(
    cam_json: dict, width: int, height: int
) -> tuple[float, float, float, float]:

    fx = float(cam_json["fx"]) * width
    fy = float(cam_json["fy"]) * height
    cx = float(cam_json["cx"]) * width
    cy = float(cam_json["cy"]) * height
    return fx, fy, cx, cy


def load_wilor_hand(wilor_dir: str | Path, case_id: str, width: int, height: int):

    wilor_dir = Path(wilor_dir)
    obj = wilor_dir / "selected_hand.obj"
    verts = []
    with open(obj, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    verts = np.asarray(verts, dtype=np.float64)
    if verts.shape != (778, 3):
        raise ValueError("WiLoR must supply 778 XYZ hand vertices")
    cam_path = wilor_dir / f"{case_id}_cam.json"
    if not cam_path.is_file():
        cands = sorted(wilor_dir.glob("*_cam.json"))
        if len(cands) != 1:
            raise FileNotFoundError(f"Expected one matching camera JSON under {cam_path}")
        cam_path = cands[0]
    cam = json.loads(cam_path.read_text(encoding="utf-8"))
    if float(verts[:, 2].mean()) >= 0:
        raise ValueError("WiLoR vertices must lie in front of the OpenGL camera along negative Z")
    return verts, intrinsics_px_from_wilor_cam(cam, width, height)


def build_frame(
    joints_cam: np.ndarray,
    verts_cam_capped: np.ndarray,
    K: tuple[float, float, float, float],
    union_mask: np.ndarray,
    *,
    output_size: int = DEFAULT_IMAGE_SIZE,
    padding_ratio: float = DEFAULT_CROP_PADDING_RATIO,
    eta: float = FRAME_ETA,
    condition_source: str = "wilor_estimated_mano",
) -> dict:

    fx, fy, cx, cy = K

    j32 = np.asarray(joints_cam, dtype=np.float32)
    K32 = np.asarray([fx, fy, cx, cy], dtype=np.float32)
    depth = -j32[:, 2]
    uv32 = np.stack(
        [K32[0] * j32[:, 0] / depth + K32[2], K32[3] - K32[1] * j32[:, 1] / depth], axis=-1
    ).astype(np.float32)
    joints = j32.astype(np.float64)
    anchor_cam = compute_palm_anchor(joints, DEFAULT_PALM_JOINT_IDS)
    anchor_uv = compute_palm_anchor(uv32.astype(np.float64), DEFAULT_PALM_JOINT_IDS)
    crop = compute_symmetric_crop(
        anchor_uv,
        union_mask=np.asarray(union_mask) > 0,
        padding_ratio=padding_ratio,
        output_size=output_size,
    )
    joints_uv = uv32.astype(np.float64)
    scale, rmse = fit_weak_perspective_scale(joints, crop.to_normalized(joints_uv), anchor_cam)
    frame = build_aligned_frame(anchor_cam, scale, eta, reprojection_rmse=rmse)
    verts_aligned = frame.transform_points(np.asarray(verts_cam_capped, dtype=np.float64))
    out = {
        "frame_version": np.asarray(FRAME_VERSION),
        "coordinate_convention": np.asarray(COORD_CONVENTION),
        "anchor_joint_ids": np.asarray(DEFAULT_PALM_JOINT_IDS, dtype=np.int64),
        "palm_anchor_cam": anchor_cam.astype(np.float32),
        "palm_anchor_uv_orig": anchor_uv.astype(np.float32),
        "crop_half_size_px": np.float32(crop.half_size_px),
        "crop_size_px": np.float32(crop.crop_size_px),
        "output_size": np.int64(output_size),
        "orig_to_crop": crop.orig_to_normalized.astype(np.float32),
        "crop_to_orig": crop.normalized_to_orig.astype(np.float32),
        "orig_to_crop_pixels": crop.orig_to_output_pixels.astype(np.float32),
        "crop_pixels_to_orig": crop.output_pixels_to_orig.astype(np.float32),
        "weakpersp_scale": np.float32(scale),
        "frame_eta": np.float32(eta),
        "condition_cam_to_aligned": frame.cam_to_aligned.astype(np.float32),
        "condition_aligned_to_cam": frame.aligned_to_cam.astype(np.float32),
        "joint_reprojection_rmse": np.float32(rmse),
        "aligned_mano_max_abs": np.float32(np.abs(verts_aligned).max()),
        "mano_joints_uv_orig": joints_uv.astype(np.float32),
        "mano_joints_uv_crop": crop.to_output(joints_uv).astype(np.float32),
        "valid": np.asarray(True),
        "condition_source": np.asarray(condition_source),
        "scale_k": np.float32(frame.uniform_scale),
        "aligned_frame": frame,
        "crop": crop,
        "verts_aligned": verts_aligned,
        "crop_for_image": CropTransform(
            anchor_uv=anchor_uv.astype(np.float32).astype(np.float64),
            half_size_px=float(np.float32(crop.half_size_px)),
            output_size=output_size,
        ),
    }
    return out


def frame_arrays(frame: dict) -> dict:

    out = {}
    for k, v in frame.items():
        if k in ("aligned_frame", "crop", "crop_for_image", "verts_aligned"):
            continue
        out[k] = np.asarray(v) if not isinstance(v, np.ndarray) else v
    return out


def load_frame_override(path):

    with np.load(Path(path), allow_pickle=False) as z:
        frame = {k: z[k].copy() for k in z.files}
    required = (
        "palm_anchor_uv_orig",
        "crop_half_size_px",
        "output_size",
        "condition_cam_to_aligned",
        "condition_aligned_to_cam",
        "orig_to_crop_pixels",
        "weakpersp_scale",
        "joint_reprojection_rmse",
    )
    for key in required:
        if key not in frame:
            raise ValueError(f"Stored frame missing {key}")
        if not np.isfinite(frame[key]).all():
            raise ValueError(f"Stored frame contains nonfinite {key}")
    a = np.asarray(frame["condition_cam_to_aligned"])
    b = np.asarray(frame["condition_aligned_to_cam"])
    if a.shape != (4, 4) or b.shape != (4, 4) or not np.allclose(a @ b, np.eye(4), atol=1e-4):
        raise ValueError("Stored frame camera transforms must be inverse 4x4 matrices")
    scale = float(a[0, 0])
    if scale <= 0 or not np.allclose(a[:3, :3], np.eye(3) * scale):
        raise ValueError("Stored frame requires positive uniform scale without rotation")
    if "scale_k" in frame and not np.isclose(frame["scale_k"], scale):
        raise ValueError("Stored frame scale_k disagrees with transform")
    frame["scale_k"] = np.float32(scale)
    crop = CropTransform(
        anchor_uv=frame["palm_anchor_uv_orig"],
        half_size_px=float(frame["crop_half_size_px"]),
        output_size=int(frame["output_size"]),
    )
    if not np.allclose(frame["orig_to_crop_pixels"], crop.orig_to_output_pixels, atol=1e-4):
        raise ValueError("Stored frame crop matrix disagrees with anchor/size")
    frame.update(crop=crop, crop_for_image=crop, _stored_from=str(Path(path).resolve()))
    return frame
