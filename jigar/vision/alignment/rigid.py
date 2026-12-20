#!/usr/bin/env python3


from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


DEFAULT_THRESHOLD = 0.10
DEFAULT_TOLERANCE_PIXELS = 4
DEFAULT_LEGAL_EDIT_DILATION_PIXELS = 3
DEFAULT_MIN_ORIGINAL_COVERAGE = 0.85
DEFAULT_SEARCH_TRANSLATION_PIXELS = 16
DEFAULT_SEARCH_TRANSLATION_STEP_PIXELS = 2
DEFAULT_SEARCH_ANGLE_DEGREES = 6.0
DEFAULT_SEARCH_ANGLE_STEP_DEGREES = 1.0
DEFAULT_REFINE_TOP_K = 5
DEFAULT_STABLE_LEGAL_DILATION_PIXELS = 5
DEFAULT_STABLE_OBJECT_EROSION_PIXELS = 2
DEFAULT_TARGET_STABLE_AREA_RATIO = 0.30
DEFAULT_MIN_STABLE_PIXELS = 200
DEFAULT_MIN_STABLE_COVERAGE = 0.70
DEFAULT_MAX_COLOR_SAMPLE_PIXELS = 20000
DEFAULT_MAX_MASK_SAMPLE_PIXELS = 30000
DEFAULT_MIN_COLOR_PIXELS = 100


@dataclass(frozen=True)
class Transform2D:
    tx: float
    ty: float
    theta_deg: float
    scale: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Transform scale must be finite and positive")


@dataclass
class CandidateScore:
    transform: Transform2D
    score: float
    color_loss: float
    affine_rmse: float
    zero_mean_ncc: float
    sampled_original_coverage: float
    sampled_stable_coverage: float
    color_pixels: int
    affine_rgb: list[dict[str, float]]
    scale_regularization: float = 0.0
    contour_loss: float = 0.0
    contour_pixels: int = 0
    contour_median_distance: float | None = None


def pil_nearest_resample():
    return getattr(Image, "Resampling", Image).NEAREST


def pil_bicubic_resample():
    return getattr(Image, "Resampling", Image).BICUBIC


def pil_affine_transform():
    return getattr(getattr(Image, "Transform", Image), "AFFINE", Image.AFFINE)


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool)
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    size = radius * 2 + 1
    return np.asarray(image.filter(ImageFilter.MaxFilter(size)), dtype=np.uint8) > 127


def erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool)
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    size = radius * 2 + 1
    return np.asarray(image.filter(ImageFilter.MinFilter(size)), dtype=np.uint8) > 127


def mask_area(mask: np.ndarray) -> int:
    return int(np.count_nonzero(mask))


def stable_visible_mask(
    original_object: np.ndarray,
    legal_edit: np.ndarray,
    *,
    legal_dilation: int,
    object_erosion: int,
    target_area_ratio: float,
    min_pixels: int,
) -> tuple[np.ndarray, dict[str, object]]:
    original_area = max(1, mask_area(original_object))
    candidates: list[tuple[str, np.ndarray, int | None, int]] = []

    legal_radii: list[int | None] = [
        max(0, int(legal_dilation)),
        max(0, int(legal_dilation) // 2),
        0,
        None,
    ]
    erosion_radii = [
        max(0, int(object_erosion)),
        max(0, int(object_erosion) // 2),
        0,
    ]

    seen: set[tuple[int | None, int]] = set()
    for legal_radius in legal_radii:
        for erosion_radius in erosion_radii:
            key = (legal_radius, erosion_radius)
            if key in seen:
                continue
            seen.add(key)
            stable = erode_mask(original_object, erosion_radius)
            if legal_radius is not None:
                stable = stable & (~dilate_mask(legal_edit, legal_radius))
            candidates.append(
                ("relaxed" if legal_radius is None else "masked", stable, legal_radius, erosion_radius)
            )

    best = max(candidates, key=lambda item: mask_area(item[1]))
    for mode, stable, legal_radius, erosion_radius in candidates:
        area = mask_area(stable)
        ratio = float(area) / float(original_area)
        if area >= int(min_pixels) and ratio >= float(target_area_ratio):
            return stable, {
                "mode": mode,
                "legal_dilation_pixels": legal_radius,
                "object_erosion_pixels": erosion_radius,
                "area": area,
                "area_ratio_to_original_object": ratio,
                "met_target": True,
            }

    mode, stable, legal_radius, erosion_radius = best
    area = mask_area(stable)
    return stable, {
        "mode": mode,
        "legal_dilation_pixels": legal_radius,
        "object_erosion_pixels": erosion_radius,
        "area": area,
        "area_ratio_to_original_object": float(area) / float(original_area),
        "met_target": False,
    }


def coords_from_mask(mask: np.ndarray, max_points: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask)
    if max_points is not None and max_points > 0 and len(xs) > max_points:
        indices = np.linspace(0, len(xs) - 1, int(max_points), dtype=np.int64)
        xs = xs[indices]
        ys = ys[indices]
    return xs.astype(np.float32), ys.astype(np.float32)


def alignment_center(original_object: np.ndarray, inpaint_object: np.ndarray) -> tuple[float, float]:
    union = original_object | inpaint_object
    ys, xs = np.nonzero(union)
    if len(xs) == 0:
        height, width = original_object.shape
        return (width - 1) / 2.0, (height - 1) / 2.0
    return float(xs.mean()), float(ys.mean())


def inverse_map_coords(
    xs: np.ndarray,
    ys: np.ndarray,
    transform: Transform2D,
    center_xy: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy = center_xy
    theta = math.radians(transform.theta_deg)
    cos_t = math.cos(theta) / transform.scale
    sin_t = math.sin(theta) / transform.scale
    dx = xs.astype(np.float32) - float(transform.tx) - cx
    dy = ys.astype(np.float32) - float(transform.ty) - cy
    src_x = cos_t * dx + sin_t * dy + cx
    src_y = -sin_t * dx + cos_t * dy + cy
    return src_x, src_y


def sample_bool_nearest(
    mask: np.ndarray, xs: np.ndarray, ys: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    height, width = mask.shape
    xi = np.rint(xs).astype(np.int64)
    yi = np.rint(ys).astype(np.int64)
    valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
    values = np.zeros(xs.shape, dtype=bool)
    values[valid] = mask[yi[valid], xi[valid]]
    return values, valid


def sample_rgb_bilinear(
    image: np.ndarray, xs: np.ndarray, ys: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    valid = (xs >= 0.0) & (xs <= width - 1) & (ys >= 0.0) & (ys <= height - 1)
    x = np.clip(xs, 0, width - 1).astype(np.float32)
    y = np.clip(ys, 0, height - 1).astype(np.float32)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    wx = (x - x0).reshape(-1, 1)
    wy = (y - y0).reshape(-1, 1)

    top = image[y0, x0].astype(np.float32) * (1.0 - wx) + image[y0, x1].astype(np.float32) * wx
    bottom = image[y1, x0].astype(np.float32) * (1.0 - wx) + image[y1, x1].astype(np.float32) * wx
    values = top * (1.0 - wy) + bottom * wy
    return values, valid


def color_metrics(
    original_pixels: np.ndarray, inpaint_pixels: np.ndarray
) -> tuple[float, float, float, list[dict[str, float]]]:
    if len(original_pixels) == 0:
        return 1.0, 255.0, 0.0, []

    y = original_pixels.astype(np.float32)
    x = inpaint_pixels.astype(np.float32)
    corrected = np.empty_like(x)
    affine_rgb: list[dict[str, float]] = []
    for channel in range(3):
        xc = x[:, channel]
        yc = y[:, channel]
        mean_x = float(xc.mean())
        mean_y = float(yc.mean())
        var_x = float(np.mean((xc - mean_x) ** 2))
        if var_x < 1e-6:
            scale = 1.0
            bias = mean_y - mean_x
        else:
            cov_xy = float(np.mean((xc - mean_x) * (yc - mean_y)))
            scale = cov_xy / var_x
            bias = mean_y - scale * mean_x
        corrected[:, channel] = scale * xc + bias
        affine_rgb.append({"scale": float(scale), "bias": float(bias)})

    affine_rmse = float(np.sqrt(np.mean((corrected - y) ** 2)))

    x0 = x - x.mean(axis=0, keepdims=True)
    y0 = y - y.mean(axis=0, keepdims=True)
    denom = float(np.sqrt(np.sum(x0 * x0) * np.sum(y0 * y0)))
    if denom <= 1e-6:
        zero_mean_ncc = 0.0
    else:
        zero_mean_ncc = float(np.sum(x0 * y0) / denom)
        zero_mean_ncc = max(-1.0, min(1.0, zero_mean_ncc))

    color_loss = affine_rmse / 255.0 + 0.10 * (1.0 - zero_mean_ncc)
    return float(color_loss), affine_rmse, zero_mean_ncc, affine_rgb


def evaluate_candidate(
    transform: Transform2D,
    *,
    original_rgb: np.ndarray,
    inpaint_rgb: np.ndarray,
    inpaint_mask: np.ndarray,
    inpaint_mask_for_coverage: np.ndarray,
    stable_xs: np.ndarray,
    stable_ys: np.ndarray,
    object_xs: np.ndarray,
    object_ys: np.ndarray,
    center_xy: tuple[float, float],
    min_original_coverage: float,
    min_stable_coverage: float,
    min_color_pixels: int,
    max_translation_pixels: int,
    max_angle_degrees: float,
    scale_penalty_weight: float = 0.0,
    max_log_scale: float = 1.0,
    contour_data: dict | None = None,
    contour_weight: float = 0.0,
    contour_distance_pixels: float = 20.0,
) -> CandidateScore:
    src_x_stable, src_y_stable = inverse_map_coords(stable_xs, stable_ys, transform, center_xy)
    stable_covered_for_color, stable_valid = sample_bool_nearest(
        inpaint_mask, src_x_stable, src_y_stable
    )
    stable_covered_for_coverage, _ = sample_bool_nearest(
        inpaint_mask_for_coverage,
        src_x_stable,
        src_y_stable,
    )
    color_region = stable_covered_for_color & stable_valid
    color_pixels = int(np.count_nonzero(color_region))
    sampled_stable_coverage = float(np.count_nonzero(stable_covered_for_coverage)) / float(
        max(1, len(stable_xs))
    )

    if color_pixels >= int(min_color_pixels):
        orig_pixels = original_rgb[
            stable_ys[color_region].astype(np.int64), stable_xs[color_region].astype(np.int64)
        ]
        inp_pixels, rgb_valid = sample_rgb_bilinear(
            inpaint_rgb,
            src_x_stable[color_region],
            src_y_stable[color_region],
        )
        if not np.all(rgb_valid):
            orig_pixels = orig_pixels[rgb_valid]
            inp_pixels = inp_pixels[rgb_valid]
        color_loss, affine_rmse, zero_mean_ncc, affine_rgb = color_metrics(orig_pixels, inp_pixels)
    else:
        color_loss = 1.0
        affine_rmse = 255.0
        zero_mean_ncc = 0.0
        affine_rgb = []

    src_x_obj, src_y_obj = inverse_map_coords(object_xs, object_ys, transform, center_xy)
    object_covered, _ = sample_bool_nearest(inpaint_mask_for_coverage, src_x_obj, src_y_obj)
    sampled_original_coverage = float(np.count_nonzero(object_covered)) / float(max(1, len(object_xs)))

    coverage_penalty = max(0.0, float(min_original_coverage) - sampled_original_coverage) ** 2
    stable_penalty = max(0.0, float(min_stable_coverage) - sampled_stable_coverage) ** 2
    tx_penalty = (float(transform.tx) / max(1.0, float(max_translation_pixels))) ** 2
    ty_penalty = (float(transform.ty) / max(1.0, float(max_translation_pixels))) ** 2
    theta_penalty = (float(transform.theta_deg) / max(1e-6, float(max_angle_degrees))) ** 2
    scale_regularization = (
        scale_penalty_weight * (math.log(transform.scale) / max(1e-6, max_log_scale)) ** 2
    )
    contour_loss = 0.0
    contour_pixels = 0
    contour_median = None
    if contour_data is not None:
        sx, sy = inverse_map_coords(contour_data["xs"], contour_data["ys"], transform, center_xy)
        distances, valid = sample_rgb_bilinear(contour_data["distance"], sx, sy)
        distances = distances[:, 0] * transform.scale
        distances[~valid] = max(original_rgb.shape[:2])
        contour_pixels = len(distances)
        contour_median = float(np.median(distances))
        contour_loss = float(np.minimum(distances / contour_distance_pixels, 1.0).mean())
    score = (
        color_loss
        + scale_regularization
        + contour_weight * contour_loss
        + 2.00 * coverage_penalty
        + 0.50 * stable_penalty
        + 0.005 * (tx_penalty + ty_penalty + theta_penalty)
    )

    return CandidateScore(
        transform=transform,
        score=float(score),
        color_loss=float(color_loss),
        affine_rmse=float(affine_rmse),
        zero_mean_ncc=float(zero_mean_ncc),
        sampled_original_coverage=float(sampled_original_coverage),
        sampled_stable_coverage=float(sampled_stable_coverage),
        color_pixels=color_pixels,
        affine_rgb=affine_rgb,
        scale_regularization=float(scale_regularization),
        contour_loss=contour_loss,
        contour_pixels=contour_pixels,
        contour_median_distance=contour_median,
    )


def value_range(limit: float, step: float) -> list[float]:
    if limit < 0:
        raise ValueError("Search limits must be non-negative")
    if step <= 0:
        raise ValueError("Search steps must be positive")
    values = np.arange(-float(limit), float(limit) + float(step) * 0.5, float(step), dtype=np.float32)
    return [float(v) for v in values]


def candidate_key(transform: Transform2D) -> tuple[int, int, int, int]:
    return (
        int(round(transform.tx * 1000.0)),
        int(round(transform.ty * 1000.0)),
        int(round(transform.theta_deg * 1000.0)),
        int(round(transform.scale * 1000000.0)),
    )


def search_alignment(
    *,
    original_rgb: np.ndarray,
    inpaint_rgb: np.ndarray,
    original_object: np.ndarray,
    inpaint_object: np.ndarray,
    stable_visible: np.ndarray,
    center_xy: tuple[float, float],
    args: argparse.Namespace,
    visible_boundary: np.ndarray | None = None,
) -> tuple[CandidateScore, list[CandidateScore]]:
    stable_xs, stable_ys = coords_from_mask(stable_visible, args.max_color_sample_pixels)
    object_xs, object_ys = coords_from_mask(original_object, args.max_mask_sample_pixels)
    if len(stable_xs) == 0:
        raise ValueError("Stable visible region is empty; cannot estimate color alignment")
    if len(object_xs) == 0:
        raise ValueError("Original object mask is empty; cannot estimate alignment")

    coverage_tolerance = max(0, int(getattr(args, "tolerance_pixels", DEFAULT_TOLERANCE_PIXELS)))
    inpaint_mask_for_coverage = dilate_mask(inpaint_object, coverage_tolerance)
    translations = value_range(args.search_translation_pixels, args.search_translation_step_pixels)
    angles = value_range(args.search_angle_degrees, args.search_angle_step_degrees)
    scale_min = float(getattr(args, "search_scale_min", 1.0))
    scale_max = float(getattr(args, "search_scale_max", 1.0))
    scale_step = float(getattr(args, "search_scale_step", 0.05))
    scale_fine = float(getattr(args, "refine_scale_step", 0.005))
    if not (0 < scale_min <= scale_max and scale_step > 0 and 0 < scale_fine <= scale_step):
        raise ValueError("Invalid scale search range or step")
    scales = [float(v) for v in np.arange(scale_min, scale_max, scale_step)] + [scale_max]
    if scale_min <= 1.0 <= scale_max:
        scales.append(1.0)
    scales = sorted(set(round(v, 8) for v in scales))
    max_log_scale = max(abs(math.log(scale_min)), abs(math.log(scale_max)))
    contour_data = None
    if (
        visible_boundary is not None
        and np.count_nonzero(visible_boundary) >= getattr(args, "min_contour_pixels", 30)
        and getattr(args, "contour_weight", 0) > 0
    ):
        from scipy.ndimage import distance_transform_edt, binary_erosion

        bx, by = coords_from_mask(visible_boundary, getattr(args, "max_contour_sample_pixels", 2000))
        candidate_boundary = inpaint_object & ~binary_erosion(inpaint_object, border_value=0)
        distance = distance_transform_edt(~candidate_boundary).astype(np.float32)
        contour_data = dict(xs=bx, ys=by, distance=distance[..., None])

    def evaluate(transform):
        return evaluate_candidate(
            transform,
            original_rgb=original_rgb,
            inpaint_rgb=inpaint_rgb,
            inpaint_mask=inpaint_object,
            inpaint_mask_for_coverage=inpaint_mask_for_coverage,
            stable_xs=stable_xs,
            stable_ys=stable_ys,
            object_xs=object_xs,
            object_ys=object_ys,
            center_xy=center_xy,
            min_original_coverage=args.min_original_coverage,
            min_stable_coverage=args.min_stable_coverage,
            min_color_pixels=args.min_color_pixels,
            max_translation_pixels=args.search_translation_pixels,
            max_angle_degrees=args.search_angle_degrees,
            scale_penalty_weight=float(getattr(args, "scale_penalty_weight", 0.0)),
            max_log_scale=max_log_scale,
            contour_data=contour_data,
            contour_weight=float(getattr(args, "contour_weight", 0.0)),
            contour_distance_pixels=float(getattr(args, "contour_distance_pixels", 20.0)),
        )

    scores = [
        evaluate(Transform2D(tx, ty, theta, scale))
        for scale in scales
        for theta in angles
        for ty in translations
        for tx in translations
    ]
    scores.sort(key=lambda item: item.score)
    if args.refine_top_k <= 0:
        return scores[0], scores

    refine_seen = {candidate_key(item.transform) for item in scores}
    top_candidates = scores[: max(1, int(args.refine_top_k))]
    spatial_step = max(1.0, float(args.search_translation_step_pixels) / 2)
    angular_step = max(0.5, float(args.search_angle_step_degrees) / 2)
    scaling_step = max(scale_fine, scale_step / 2)
    while True:
        level_scores = []
        for candidate in top_candidates:
            base = candidate.transform
            for scale in (base.scale - scaling_step, base.scale, base.scale + scaling_step):
                if not scale_min - 1e-9 <= scale <= scale_max + 1e-9:
                    continue
                scale = min(scale_max, max(scale_min, scale))
                for theta in (
                    base.theta_deg - angular_step,
                    base.theta_deg,
                    base.theta_deg + angular_step,
                ):
                    if abs(theta) > args.search_angle_degrees + args.search_angle_step_degrees:
                        continue
                    for ty in (base.ty - spatial_step, base.ty, base.ty + spatial_step):
                        if (
                            abs(ty)
                            > args.search_translation_pixels + args.search_translation_step_pixels
                        ):
                            continue
                        for tx in (base.tx - spatial_step, base.tx, base.tx + spatial_step):
                            if (
                                abs(tx)
                                > args.search_translation_pixels + args.search_translation_step_pixels
                            ):
                                continue
                            transform = Transform2D(float(tx), float(ty), float(theta), float(scale))
                            key = candidate_key(transform)
                            if key in refine_seen:
                                continue
                            refine_seen.add(key)
                            level_scores.append(evaluate(transform))
        scores.extend(level_scores)
        top_candidates = sorted(top_candidates + level_scores, key=lambda item: item.score)[
            : max(1, int(args.refine_top_k))
        ]
        if (
            spatial_step <= 1
            and angular_step <= 0.5
            and (scaling_step <= scale_fine or scale_min == scale_max)
        ):
            break
        spatial_step = max(1.0, spatial_step / 2)
        angular_step = max(0.5, angular_step / 2)
        scaling_step = max(scale_fine, scaling_step / 2)
    scores.sort(key=lambda item: item.score)
    return scores[0], scores


def inverse_affine_coeffs(
    transform: Transform2D, center_xy: tuple[float, float]
) -> tuple[float, float, float, float, float, float]:
    cx, cy = center_xy
    theta = math.radians(transform.theta_deg)
    cos_t = math.cos(theta) / transform.scale
    sin_t = math.sin(theta) / transform.scale
    a = cos_t
    b = sin_t
    c = cx - cos_t * (transform.tx + cx) - sin_t * (transform.ty + cy)
    d = -sin_t
    e = cos_t
    f = cy + sin_t * (transform.tx + cx) - cos_t * (transform.ty + cy)
    return (a, b, c, d, e, f)


def warp_mask_to_original(
    mask: np.ndarray,
    transform: Transform2D,
    center_xy: tuple[float, float],
    size: tuple[int, int],
) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    coeffs = inverse_affine_coeffs(transform, center_xy)
    try:
        warped = image.transform(
            size,
            pil_affine_transform(),
            coeffs,
            resample=pil_nearest_resample(),
            fillcolor=0,
        )
    except TypeError:
        warped = image.transform(
            size,
            pil_affine_transform(),
            coeffs,
            resample=pil_nearest_resample(),
        )
    return np.asarray(warped, dtype=np.uint8) > 127


def drift_metrics(
    *,
    original_object: np.ndarray,
    candidate_object: np.ndarray,
    legal_edit: np.ndarray,
    tolerance_pixels: int,
) -> dict[str, object]:
    tolerance = max(0, int(tolerance_pixels))
    candidate_tolerated = dilate_mask(candidate_object, tolerance)
    legal_or_original_tolerated = dilate_mask(original_object | legal_edit, tolerance)
    lost_original = original_object & (~candidate_tolerated)
    illegal_new = candidate_object & (~legal_or_original_tolerated)
    denominator = max(1, mask_area(original_object))
    drift_pixels = mask_area(lost_original) + mask_area(illegal_new)
    candidate_area = max(1, mask_area(candidate_object))
    return {
        "drift_pixels": int(drift_pixels),
        "drift_ratio": float(drift_pixels) / float(denominator),
        "lost_original_pixels": mask_area(lost_original),
        "illegal_new_pixels": mask_area(illegal_new),
        "illegal_new_ratio_to_candidate": float(mask_area(illegal_new)) / float(candidate_area),
        "lost_original_mask": lost_original,
        "illegal_new_mask": illegal_new,
    }


def score_to_json(score: CandidateScore) -> dict[str, object]:
    return {
        "tx_pixels": float(score.transform.tx),
        "ty_pixels": float(score.transform.ty),
        "theta_degrees": float(score.transform.theta_deg),
        "scale": float(score.transform.scale),
        "scale_regularization": float(score.scale_regularization),
        "contour_loss": float(score.contour_loss),
        "contour_pixels": int(score.contour_pixels),
        "contour_median_distance_pixels": score.contour_median_distance,
        "score": float(score.score),
        "color_loss": float(score.color_loss),
        "affine_rmse": float(score.affine_rmse),
        "zero_mean_ncc": float(score.zero_mean_ncc),
        "sampled_original_coverage": float(score.sampled_original_coverage),
        "sampled_stable_coverage": float(score.sampled_stable_coverage),
        "color_pixels": int(score.color_pixels),
        "affine_rgb": score.affine_rgb,
    }
