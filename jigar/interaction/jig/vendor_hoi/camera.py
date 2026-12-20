#!/usr/bin/env python3


from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODELS = ("persp", "weak_aniso", "weak_iso")


def load_camera(assets_dir: Path) -> dict:
    cp = json.loads((assets_dir / "camera_params.json").read_text(encoding="utf-8"))
    return {k: float(cp[k]) for k in ("fx", "fy", "cx", "cy")} | {"size": int(cp["width"])}


def uv_crop_to_pixels(uv_crop, output_size: int) -> np.ndarray:

    return (np.asarray(uv_crop, np.float64) * 0.5 + 0.5) * (output_size - 1)


def project_perspective(cam_points, camera, orig_to_crop_pixels) -> np.ndarray:

    cam = np.asarray(cam_points, np.float64)
    depth = -cam[:, 2]
    uv_orig = np.stack(
        [
            camera["fx"] * cam[:, 0] / depth + camera["cx"],
            -camera["fy"] * cam[:, 1] / depth + camera["cy"],
        ],
        axis=1,
    )
    M = np.asarray(orig_to_crop_pixels, np.float64)
    return uv_orig @ M[:2, :2].T + M[:2, 2]


def fit_weak(joints_cam, joints_uv_crop_px, *, isotropic: bool) -> tuple:

    cam = np.asarray(joints_cam, np.float64)
    tgt = np.asarray(joints_uv_crop_px, np.float64)
    if isotropic:
        n = len(cam)
        A = np.zeros((2 * n, 3))
        A[:n, 0] = cam[:, 0]
        A[n:, 0] = -cam[:, 1]
        A[:n, 1] = 1.0
        A[n:, 2] = 1.0
        b = np.concatenate([tgt[:, 0], tgt[:, 1]])
        s, ox, oy = np.linalg.lstsq(A, b, rcond=None)[0]
        return np.array([s, -s]), np.array([ox, oy])
    sx, ox = np.polyfit(cam[:, 0], tgt[:, 0], 1)
    sy, oy = np.polyfit(cam[:, 1], tgt[:, 1], 1)
    return np.array([sx, sy]), np.array([ox, oy])


def project_weak(cam_points, scale, offset) -> np.ndarray:
    cam = np.asarray(cam_points, np.float64)
    return cam[:, :2] * np.asarray(scale)[None, :] + np.asarray(offset)[None, :]


def reflect_depth(cam_points, normals=None):

    out = np.asarray(cam_points, np.float64).copy()
    out[:, 2] = 2.0 * out[:, 2].mean() - out[:, 2]
    if normals is None:
        return out
    n = np.asarray(normals, np.float64).copy()
    n[:, 2] = -n[:, 2]
    return out, n
