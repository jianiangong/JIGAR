from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .hcca_constants import (
    DEFAULT_CROP_PADDING_RATIO,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_PALM_JOINT_IDS,
    FRAME_VERSION,
)


def _as_float_array(value, shape_tail: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape[-len(shape_tail) :] != shape_tail:
        raise ValueError(f"{name} must end in shape {shape_tail}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def compute_palm_anchor(
    joints: np.ndarray,
    joint_ids: Sequence[int] = DEFAULT_PALM_JOINT_IDS,
    weights: np.ndarray | None = None,
) -> np.ndarray:

    joints = np.asarray(joints, dtype=np.float64)
    if joints.ndim != 2 or joints.shape[1] not in (2, 3):
        raise ValueError(f"joints must have shape [J,2] or [J,3], got {joints.shape}")
    ids = np.asarray(tuple(joint_ids), dtype=np.int64)
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("joint_ids must be a non-empty 1D sequence")
    if ids.min() < 0 or ids.max() >= len(joints):
        raise IndexError(f"joint_ids {ids.tolist()} are invalid for {len(joints)} joints")
    selected = joints[ids]
    if not np.all(np.isfinite(selected)):
        raise ValueError("selected palm joints contain non-finite values")

    if weights is None:
        return selected.mean(axis=0)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if weights.shape != (ids.size,):
        raise ValueError(f"weights must have shape {(ids.size,)}, got {weights.shape}")
    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite and non-negative")
    weight_sum = float(weights.sum())
    if weight_sum <= 0:
        raise ValueError("weights must have a positive sum")
    return np.sum(selected * weights[:, None], axis=0) / weight_sum


def project_hunyuan_pinhole(
    points_cam: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:

    points = np.asarray(points_cam, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError(f"points_cam must be finite [N,3], got {points.shape}")
    depth = -points[:, 2]
    if np.any(depth <= 1e-8):
        raise ValueError("Hunyuan camera points must lie in front of the camera (z < 0)")
    intrinsics = np.asarray([fx, fy, cx, cy], dtype=np.float64)
    if not np.all(np.isfinite(intrinsics)) or fx <= 0 or fy <= 0:
        raise ValueError("pinhole intrinsics must be finite with positive focal lengths")
    return np.stack([fx * points[:, 0] / depth + cx, cy - fy * points[:, 1] / depth], axis=-1)


def bbox_from_mask(mask: np.ndarray) -> np.ndarray:

    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask must have shape [H,W], got {mask.shape}")
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        raise ValueError("cannot compute a crop from an empty union mask")
    return np.asarray([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float64)


@dataclass(frozen=True)
class CropTransform:
    anchor_uv: np.ndarray
    half_size_px: float
    output_size: int = DEFAULT_IMAGE_SIZE

    def __post_init__(self) -> None:
        anchor = np.asarray(self.anchor_uv, dtype=np.float64)
        if anchor.shape != (2,) or not np.all(np.isfinite(anchor)):
            raise ValueError(f"anchor_uv must be finite [2], got {anchor}")
        if not np.isfinite(self.half_size_px) or self.half_size_px <= 0:
            raise ValueError(f"half_size_px must be positive, got {self.half_size_px}")
        if self.output_size < 2:
            raise ValueError("output_size must be at least 2")
        object.__setattr__(self, "anchor_uv", anchor)

    @property
    def crop_size_px(self) -> float:
        return 2.0 * float(self.half_size_px)

    @property
    def bounds_xyxy(self) -> np.ndarray:
        u, v = self.anchor_uv
        h = float(self.half_size_px)
        return np.asarray([u - h, v - h, u + h, v + h], dtype=np.float64)

    @property
    def orig_to_normalized(self) -> np.ndarray:
        u, v = self.anchor_uv
        inv_h = 1.0 / float(self.half_size_px)
        return np.asarray(
            [[inv_h, 0.0, -u * inv_h], [0.0, inv_h, -v * inv_h], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def normalized_to_orig(self) -> np.ndarray:
        return np.linalg.inv(self.orig_to_normalized)

    @property
    def orig_to_output_pixels(self) -> np.ndarray:
        scale = (self.output_size - 1) / 2.0
        normalized_to_output = np.asarray(
            [[scale, 0.0, scale], [0.0, scale, scale], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return normalized_to_output @ self.orig_to_normalized

    @property
    def output_pixels_to_orig(self) -> np.ndarray:
        return np.linalg.inv(self.orig_to_output_pixels)

    @staticmethod
    def _transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        points = _as_float_array(points, (2,), "points")
        flat = points.reshape(-1, 2)
        homogeneous = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
        transformed = homogeneous @ matrix.T
        return transformed[:, :2].reshape(points.shape)

    def to_normalized(self, points_uv: np.ndarray) -> np.ndarray:
        return self._transform(points_uv, self.orig_to_normalized)

    def to_original(self, normalized_uv: np.ndarray) -> np.ndarray:
        return self._transform(normalized_uv, self.normalized_to_orig)

    def to_output(self, points_uv: np.ndarray) -> np.ndarray:
        return self._transform(points_uv, self.orig_to_output_pixels)

    def output_to_original(self, output_uv: np.ndarray) -> np.ndarray:
        return self._transform(output_uv, self.output_pixels_to_orig)

    def to_dict(self) -> dict:
        return {
            "anchor_uv": self.anchor_uv.tolist(),
            "half_size_px": float(self.half_size_px),
            "crop_size_px": self.crop_size_px,
            "output_size": int(self.output_size),
            "bounds_xyxy": self.bounds_xyxy.tolist(),
            "orig_to_crop_normalized": self.orig_to_normalized.tolist(),
            "crop_normalized_to_orig": self.normalized_to_orig.tolist(),
            "orig_to_crop_pixels": self.orig_to_output_pixels.tolist(),
            "crop_pixels_to_orig": self.output_pixels_to_orig.tolist(),
        }


def compute_symmetric_crop(
    anchor_uv: np.ndarray,
    *,
    union_bbox_xyxy: np.ndarray | None = None,
    union_mask: np.ndarray | None = None,
    padding_ratio: float = DEFAULT_CROP_PADDING_RATIO,
    output_size: int = DEFAULT_IMAGE_SIZE,
    min_half_size_px: float = 1.0,
) -> CropTransform:

    if (union_bbox_xyxy is None) == (union_mask is None):
        raise ValueError("provide exactly one of union_bbox_xyxy or union_mask")
    anchor = np.asarray(anchor_uv, dtype=np.float64)
    if anchor.shape != (2,) or not np.all(np.isfinite(anchor)):
        raise ValueError(f"anchor_uv must be finite [2], got {anchor}")
    bbox = (
        bbox_from_mask(union_mask)
        if union_mask is not None
        else np.asarray(union_bbox_xyxy, dtype=np.float64)
    )
    if bbox.shape != (4,) or not np.all(np.isfinite(bbox)):
        raise ValueError(f"union bbox must be finite [4], got {bbox}")
    xmin, ymin, xmax, ymax = bbox
    if xmax < xmin or ymax < ymin:
        raise ValueError(f"invalid union bbox {bbox.tolist()}")
    if not np.isfinite(padding_ratio) or padding_ratio < 1.0:
        raise ValueError("padding_ratio must be finite and >= 1")
    radius = max(
        abs(anchor[0] - xmin),
        abs(xmax - anchor[0]),
        abs(anchor[1] - ymin),
        abs(ymax - anchor[1]),
    )
    half_size = max(float(min_half_size_px), float(radius) * float(padding_ratio))
    return CropTransform(anchor_uv=anchor, half_size_px=half_size, output_size=output_size)


def fit_weak_perspective_scale(
    joints_cam: np.ndarray,
    joints_uv_normalized: np.ndarray,
    anchor_cam: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    eps: float = 1e-12,
) -> tuple[float, float]:

    joints = _as_float_array(joints_cam, (3,), "joints_cam")
    uv = _as_float_array(joints_uv_normalized, (2,), "joints_uv_normalized")
    anchor = np.asarray(anchor_cam, dtype=np.float64)
    if joints.ndim != 2 or uv.ndim != 2 or len(joints) != len(uv):
        raise ValueError(f"joint arrays must be [J,3] and [J,2], got {joints.shape}, {uv.shape}")
    if anchor.shape != (3,) or not np.all(np.isfinite(anchor)):
        raise ValueError(f"anchor_cam must be finite [3], got {anchor}")

    source_xy = joints[:, :2] - anchor[:2]
    target_xy = np.stack([uv[:, 0], -uv[:, 1]], axis=-1)
    if weights is None:
        w = np.ones(len(joints), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape != (len(joints),) or np.any(w < 0) or not np.all(np.isfinite(w)):
            raise ValueError(f"weights must be finite non-negative [{len(joints)}]")
    valid = w > 0
    if valid.sum() < 2:
        raise ValueError("at least two joints need positive weights")
    numerator = np.sum(w[:, None] * source_xy * target_xy)
    denominator = np.sum(w[:, None] * source_xy * source_xy)
    if denominator <= eps:
        raise ValueError("degenerate 3D joints cannot determine weak-perspective scale")
    scale = float(numerator / denominator)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"fitted weak-perspective scale must be positive, got {scale}")
    residual = scale * source_xy - target_xy
    rmse = float(np.sqrt(np.sum(w[:, None] * residual * residual) / (2.0 * w.sum())))
    return scale, rmse


@dataclass(frozen=True)
class AlignedFrame:
    anchor_cam: np.ndarray
    weakpersp_scale: float
    eta: float
    translation_xy: np.ndarray
    reprojection_rmse: float | None = None
    frame_version: str = FRAME_VERSION

    def __post_init__(self) -> None:
        anchor = np.asarray(self.anchor_cam, dtype=np.float64)
        translation = np.asarray(self.translation_xy, dtype=np.float64)
        if anchor.shape != (3,) or not np.all(np.isfinite(anchor)):
            raise ValueError(f"anchor_cam must be finite [3], got {anchor}")
        if translation.shape != (2,) or not np.all(np.isfinite(translation)):
            raise ValueError(f"translation_xy must be finite [2], got {translation}")
        if not np.isfinite(self.weakpersp_scale) or self.weakpersp_scale <= 0:
            raise ValueError("weakpersp_scale must be positive")
        if not np.isfinite(self.eta) or not 0 < self.eta <= 1:
            raise ValueError("eta must lie in (0,1]")
        object.__setattr__(self, "anchor_cam", anchor)
        object.__setattr__(self, "translation_xy", translation)

    @property
    def uniform_scale(self) -> float:
        return float(self.eta * self.weakpersp_scale)

    @property
    def cam_to_aligned(self) -> np.ndarray:
        scale = self.uniform_scale
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] *= scale
        matrix[:3, 3] = -scale * self.anchor_cam
        matrix[0, 3] += self.eta * self.translation_xy[0]
        matrix[1, 3] += self.eta * self.translation_xy[1]
        return matrix

    @property
    def aligned_to_cam(self) -> np.ndarray:
        return np.linalg.inv(self.cam_to_aligned)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        points = _as_float_array(points, (3,), "points")
        flat = points.reshape(-1, 3)
        homogeneous = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
        transformed = homogeneous @ self.cam_to_aligned.T
        return transformed[:, :3].reshape(points.shape)

    def inverse_points(self, points: np.ndarray) -> np.ndarray:
        points = _as_float_array(points, (3,), "points")
        flat = points.reshape(-1, 3)
        homogeneous = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
        transformed = homogeneous @ self.aligned_to_cam.T
        return transformed[:, :3].reshape(points.shape)

    def projected_crop_uv(self, aligned_points: np.ndarray) -> np.ndarray:
        points = _as_float_array(aligned_points, (3,), "aligned_points")
        return np.stack([points[..., 0] / self.eta, -points[..., 1] / self.eta], axis=-1)

    def to_dict(self) -> dict:
        return {
            "frame_version": self.frame_version,
            "anchor_cam": self.anchor_cam.tolist(),
            "weakpersp_scale": float(self.weakpersp_scale),
            "eta": float(self.eta),
            "translation_xy": self.translation_xy.tolist(),
            "reprojection_rmse": None
            if self.reprojection_rmse is None
            else float(self.reprojection_rmse),
            "cam_to_aligned": self.cam_to_aligned.tolist(),
            "aligned_to_cam": self.aligned_to_cam.tolist(),
        }


def build_aligned_frame(
    anchor_cam: np.ndarray,
    weakpersp_scale: float,
    eta: float,
    *,
    translation_xy: Iterable[float] = (0.0, 0.0),
    reprojection_rmse: float | None = None,
) -> AlignedFrame:
    return AlignedFrame(
        anchor_cam=np.asarray(anchor_cam, dtype=np.float64),
        weakpersp_scale=float(weakpersp_scale),
        eta=float(eta),
        translation_xy=np.asarray(tuple(translation_xy), dtype=np.float64),
        reprojection_rmse=reprojection_rmse,
    )
