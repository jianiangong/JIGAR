from pathlib import Path
from types import SimpleNamespace
from ...pipeline.io import write_json, read_json, sha

DEFAULTS = dict(
    enabled=True,
    search_translation_pixels=128,
    search_translation_step_pixels=16,
    search_angle_degrees=6.0,
    search_angle_step_degrees=2.0,
    refine_top_k=5,
    stable_legal_dilation_pixels=5,
    stable_object_erosion_pixels=2,
    target_stable_area_ratio=0.30,
    min_stable_pixels=200,
    min_color_pixels=100,
    max_color_sample_pixels=20000,
    max_mask_sample_pixels=30000,
    min_original_coverage=0.85,
    min_stable_coverage=0.70,
    tolerance_pixels=0,
    threshold=0.10,
    crop_padding=0.10,
    fail_on_qc=False,
    bbox_min_area_ratio=0.85,
    bbox_min_inside_ratio=0.85,
    search_scale_min=0.8,
    search_scale_max=1.2,
    search_scale_step=0.05,
    refine_scale_step=0.005,
    scale_penalty_weight=0.005,
    contour_weight=0.15,
    contour_distance_pixels=20.0,
    min_contour_pixels=30,
    max_contour_sample_pixels=2000,
)


def options(cfg):
    c = {**DEFAULTS, **cfg.get("align_inpaint", {})}

    import math

    c["tolerance_pixels"] = 0
    v = c["min_original_coverage"]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < v <= 1:
        raise ValueError("align_inpaint.min_original_coverage must be in (0,1]")
    for key in (
        "search_scale_min",
        "search_scale_max",
        "search_scale_step",
        "refine_scale_step",
        "scale_penalty_weight",
    ):
        if isinstance(c[key], bool) or not isinstance(c[key], (int, float)) or not math.isfinite(c[key]):
            raise ValueError(f"align_inpaint.{key} must be finite numeric")
    if not (
        0 < c["search_scale_min"] <= c["search_scale_max"]
        and 0 < c["refine_scale_step"] <= c["search_scale_step"]
        and c["scale_penalty_weight"] >= 0
    ):
        raise ValueError("Invalid alignment scale range, step or penalty")
    for key in (
        "contour_weight",
        "contour_distance_pixels",
        "min_contour_pixels",
        "max_contour_sample_pixels",
    ):
        if (
            isinstance(c[key], bool)
            or not isinstance(c[key], (int, float))
            or not math.isfinite(c[key])
            or c[key] < 0
            or (key != "contour_weight" and c[key] == 0)
        ):
            raise ValueError(f"Invalid align_inpaint.{key}")
    for key in ("enabled", "fail_on_qc"):
        if not isinstance(c[key], bool):
            raise ValueError(f"align_inpaint.{key} must be boolean")
    for key in (
        "search_translation_step_pixels",
        "search_angle_step_degrees",
        "max_color_sample_pixels",
        "max_mask_sample_pixels",
    ):
        if c[key] <= 0:
            raise ValueError(f"align_inpaint.{key} must be positive")
    for key in ("search_translation_pixels", "search_angle_degrees", "crop_padding", "tolerance_pixels"):
        if c[key] < 0:
            raise ValueError(f"align_inpaint.{key} must be nonnegative")
    return c


def load_model(cfg, items):
    return None


def read_mask(path, size):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        if im.size != size:
            raise ValueError(f"Mask must use original image canvas: {path}")
        return np.asarray(im.convert("L")) > 127


def transform_matrix(transform, center):
    import numpy as np
    from . import rigid

    inverse = np.eye(3)
    inverse[:2] = np.asarray(rigid.inverse_affine_coeffs(transform, center)).reshape(2, 3)
    return np.linalg.inv(inverse)


def warp_complete(rgb, mask, matrix, padding):

    import numpy as np
    from PIL import Image

    h, w = mask.shape
    yy, xx = np.nonzero(mask)
    if not len(xx):
        raise ValueError("Empty completed object mask")
    corners = np.array(
        [
            [xx.min(), yy.min(), 1],
            [xx.max() + 1, yy.min(), 1],
            [xx.max() + 1, yy.max() + 1, 1],
            [xx.min(), yy.max() + 1, 1],
        ]
    )
    mapped = (corners @ matrix.T)[:, :2]
    lo = np.minimum([0, 0], np.floor(mapped.min(0) - 2)).astype(int)
    hi = np.maximum([w, h], np.ceil(mapped.max(0) + 2)).astype(int)
    size = tuple((hi - lo).tolist())
    offset = -lo
    orig_to_canvas = np.eye(3)
    orig_to_canvas[:2, 2] = offset
    forward = orig_to_canvas @ matrix
    inverse = np.linalg.inv(forward)
    coeffs = tuple(inverse[:2].ravel())

    a = mask.astype(np.float32)

    def warp_float(x):
        return np.asarray(
            Image.fromarray(x.astype(np.float32)).transform(
                size, Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR
            )
        )

    wa = warp_float(a)
    channels = [warp_float(rgb[:, :, k] * a) / np.maximum(wa, 1e-6) for k in range(3)]
    wrgb = np.clip(np.stack(channels, -1), 0, 255).round().astype(np.uint8)
    wm = (
        np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).transform(
                size, Image.Transform.AFFINE, coeffs, resample=Image.Resampling.NEAREST
            )
        )
        > 127
    )
    wrgb[~wm] = 0
    rgba = np.dstack([wrgb, wm.astype(np.uint8) * 255])
    y, x = np.nonzero(wm)
    margin = round(max(np.ptp(x) + 1, np.ptp(y) + 1) * padding)
    box = [
        max(0, int(x.min()) - margin),
        max(0, int(y.min()) - margin),
        min(size[0], int(x.max()) + 1 + margin),
        min(size[1], int(y.max()) + 1 + margin),
    ]
    return rgba, wm, box, orig_to_canvas


def bbox_metrics(mask, original_to_canvas, reference_bbox, *, min_area=0.85, min_inside=0.85):

    import numpy as np

    yy, xx = np.nonzero(mask)
    if not len(xx):
        raise ValueError("Empty aligned mask")
    offset = np.asarray(original_to_canvas)[:2, 2]
    box = np.array([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1], float) - np.tile(offset, 2)
    ref = np.asarray(reference_bbox, float)
    area = float(np.prod(box[2:] - box[:2]))
    ref_area = float(np.prod(ref[2:] - ref[:2]))
    if ref_area <= 0 or not np.isfinite(ref).all():
        raise ValueError("Invalid raw VLM bbox")
    intersection = float(
        np.prod(np.maximum(0, np.minimum(box[2:], ref[2:]) - np.maximum(box[:2], ref[:2])))
    )
    area_ratio = area / ref_area
    inside_ratio = intersection / area
    return dict(
        candidate_bbox_original=box.tolist(),
        vlm_bbox_original=ref.tolist(),
        area_ratio=area_ratio,
        inside_ratio=inside_ratio,
        min_area_ratio=min_area,
        min_inside_ratio=min_inside,
        area_passed=bool(area_ratio >= min_area),
        inside_passed=bool(inside_ratio >= min_inside),
        passed=bool(area_ratio >= min_area and inside_ratio >= min_inside),
    )


def run_case(model, case, cfg, *, stage=None):
    import numpy as np
    from PIL import Image
    from . import rigid

    c = options(cfg)
    root = Path(case["root"])
    cid = case["id"]
    out = root / "alignment"
    out.mkdir(exist_ok=True)

    for path in out.glob("candidate_*.png"):
        path.unlink()
    for name in (
        "object_rgba.png",
        "object_mask.png",
        "object_crop_rgba.png",
        "object_crop_white.png",
        "object_white.png",
        "overlay.png",
        "alignment.json",
    ):
        (out / name).unlink(missing_ok=True)
    raw = root / f"inpaint/{cid}_flux_raw_full.png"
    seg = root / "hoi_segment"
    candidate_dir = seg / "obj_inpaint_segment"
    with Image.open(case["image"]) as im:
        original = np.asarray(im.convert("RGB"))
        size = im.size
    with Image.open(raw) as im:
        if im.size != size:
            raise ValueError("Completed RGB must be in the original image canvas")
        rgb = np.asarray(im.convert("RGB"))
    obj = read_mask(seg / "original/object_mask.png", size)
    summary = read_json(candidate_dir / "segment_summary.json")
    selection = summary["object_selection"]
    reference_bbox = selection["raw_vlm_bbox"]
    if selection.get("vlm_sha256") != sha(root / "VLM_description.json"):
        raise ValueError(
            "VLM description changed or candidate provenance is missing; rerun segment_inpaint"
        )
    if selection.get("inpaint_sha256") and selection["inpaint_sha256"] != sha(raw):
        raise ValueError("Completion image changed since segmentation; rerun segment_inpaint")

    with np.load(candidate_dir / "candidates.npz", allow_pickle=False) as data:
        shape = tuple(data["image_shape"].tolist())
        if shape != (size[1], size[0]):
            raise ValueError("Candidate archive canvas differs from original")
        masks = np.unpackbits(data["packed_masks"], axis=2, count=size[0]).astype(bool)
        candidate_scores = data["scores"].copy()
        indices = data["indices"].copy()
    if len(masks) != len(candidate_scores) or len(masks) != len(indices):
        raise ValueError("Invalid candidate archive lengths")
    legal_path = root / "inpaint/legal_edit_mask.png"
    if legal_path.is_file():
        legal = read_mask(legal_path, size)
    else:
        legal = rigid.dilate_mask(read_mask(seg / "original/hand_mask.png", size), 3)
    stable, info = rigid.stable_visible_mask(
        obj,
        legal,
        legal_dilation=c["stable_legal_dilation_pixels"],
        object_erosion=c["stable_object_erosion_pixels"],
        target_area_ratio=c["target_stable_area_ratio"],
        min_pixels=c["min_stable_pixels"],
    )

    from scipy.ndimage import binary_erosion

    visible_boundary = (obj & ~binary_erosion(obj, border_value=0)) & ~rigid.dilate_mask(
        legal, c["stable_legal_dilation_pixels"]
    )
    contour_info = dict(
        available_pixels=int(visible_boundary.sum()),
        active=bool(c["contour_weight"] > 0 and visible_boundary.sum() >= c["min_contour_pixels"]),
        reference="original object boundary outside dilated hand/legal edit mask",
        legal_dilation_pixels=c["stable_legal_dilation_pixels"],
    )
    attempted = []
    base_record = dict(
        settings=c,
        selection_policy="highest SAM3 score covering at least min_original_coverage of original object pixels AFTER alignment; zero tolerance",
        acceptance_rule="original_pixel_coverage",
        boundary_tolerance_pixels=0,
        bbox_reference="unexpanded VLM object_bbox_2d; original pixel coordinates",
        spatial_filter_before_alignment=False,
        bbox_fallback=False,
        contour_reference=contour_info,
        transform_family="similarity",
        scale_estimation_uses_vlm_bbox=False,
        total_candidates=len(masks),
        candidate_evaluations=attempted,
        inputs={
            str(p): sha(p)
            for p in (
                Path(case["image"]),
                root / "VLM_description.json",
                raw,
                seg / "original/object_mask.png",
                candidate_dir / "candidates.npz",
                candidate_dir / "segment_summary.json",
                legal_path if legal_path.is_file() else seg / "original/hand_mask.png",
            )
        },
    )
    found = False
    ordered = selection.get("description_policy") == "specific_two_round"
    order = range(len(masks)) if ordered else np.argsort(-candidate_scores, kind="stable")
    base_record.update(
        description_policy=selection.get("description_policy"),
        segmentation_round=selection.get("round"),
        candidate_provenance=selection.get("candidate_provenance", []),
    )
    if ordered and len(masks) > selection["max_alignments"]:
        raise ValueError("Candidate archive exceeds alignment budget")
    for rank, idx in enumerate(order, 1):
        mask = masks[idx]
        sam_score = float(candidate_scores[idx])
        source_index = int(indices[idx])
        if not np.isfinite(sam_score) or (
            not ordered and sam_score < cfg.get("segment", {}).get("main_score_threshold", 0.5)
        ):
            raise ValueError(
                "Candidate archive contains a below-threshold or invalid score; rerun segment_inpaint"
            )
        center = rigid.alignment_center(obj, mask)
        if c["enabled"]:
            best, scores = rigid.search_alignment(
                original_rgb=original,
                inpaint_rgb=rgb,
                original_object=obj,
                inpaint_object=mask,
                stable_visible=stable,
                center_xy=center,
                args=SimpleNamespace(**c),
                visible_boundary=visible_boundary,
            )
            transform = best.transform
            best_info = rigid.score_to_json(best)
        else:
            transform = rigid.Transform2D(0, 0, 0)
            best_info = None
            scores = []
        matrix = transform_matrix(transform, center)
        aligned = rigid.warp_mask_to_original(mask, transform, center, size)
        tolerated = aligned
        coverage = float((obj & tolerated).sum() / max(1, obj.sum()))
        stable_cov = float((stable & tolerated).sum() / max(1, stable.sum()))
        passed = bool(
            coverage >= c["min_original_coverage"]
            and stable_cov >= c["min_stable_coverage"]
            and (best_info is None or best.color_pixels >= c["min_color_pixels"])
        )
        rgba, wm, box, orig_to_canvas = warp_complete(rgb, mask, matrix, c["crop_padding"])
        bbox = bbox_metrics(wm, orig_to_canvas, reference_bbox)
        bbox["diagnostic_only"] = True
        candidate_file = f"candidate_{rank:03d}_aligned_mask.png"
        Image.fromarray(wm.astype(np.uint8) * 255).save(out / candidate_file)
        rgba_file = f"candidate_{rank:03d}_aligned_rgba.png"
        crop_file = f"candidate_{rank:03d}_crop_white.png"
        Image.fromarray(rgba).save(out / rgba_file)
        preview = Image.fromarray(rgba).crop(box)
        white = Image.new("RGB", preview.size, "white")
        white.paste(preview.convert("RGB"), mask=preview.getchannel("A"))
        white.save(out / crop_file)
        attempted.append(
            dict(
                aligned_rgba=rgba_file,
                aligned_crop_white=crop_file,
                rank=rank,
                source_index=source_index,
                sam_score=sam_score,
                bbox=bbox,
                alignment_passed=bool(coverage >= c["min_original_coverage"]),
                quality_diagnostics_passed=passed,
                best=best_info,
                raw_to_original=matrix.tolist(),
                original_to_canvas=orig_to_canvas.tolist(),
                aligned_mask=candidate_file,
                coverage_original=coverage,
                coverage_stable=stable_cov,
            )
        )
        print(
            f"ALIGNED_CANDIDATE {cid} rank={rank} score={sam_score:.4f} bbox_area={bbox['area_ratio']:.4f} bbox_inside={bbox['inside_ratio']:.4f} coverage={coverage:.4f} passed={coverage >= c['min_original_coverage']}",
            flush=True,
        )
        write_json(
            out / "alignment.json", dict(base_record, selection_passed=False, alignment_passed=False)
        )
        if coverage >= c["min_original_coverage"]:
            found = True
            break
    if not found:
        raise ValueError(
            "No candidate passed exact original pixel coverage quality check; see alignment/alignment.json"
        )
    Image.fromarray(rgba).save(out / "object_rgba.png")
    Image.fromarray(wm.astype(np.uint8) * 255).save(out / "object_mask.png")
    white = Image.new("RGB", Image.fromarray(rgba).size, "white")
    white.paste(Image.fromarray(rgba).convert("RGB"), mask=Image.fromarray(rgba).getchannel("A"))
    white.save(out / "object_white.png")
    crop = Image.fromarray(rgba).crop(box)
    crop.save(out / "object_crop_rgba.png")
    white = Image.new("RGB", crop.size, "white")
    white.paste(crop.convert("RGB"), mask=crop.getchannel("A"))
    white.save(out / "object_crop_white.png")
    overlay = original.copy()
    overlay[obj] = (overlay[obj] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(np.uint8)
    overlay[aligned] = (overlay[aligned] * 0.5 + np.array([255, 0, 255]) * 0.5).astype(np.uint8)
    Image.fromarray(overlay).save(out / "overlay.png")

    def metrics(m):
        d = rigid.drift_metrics(
            original_object=obj,
            candidate_object=m,
            legal_edit=legal,
            tolerance_pixels=c["tolerance_pixels"],
        )
        return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}

    canvas_to_crop = np.eye(3)
    canvas_to_crop[:2, 2] = -np.asarray(box[:2])
    record = dict(
        base_record,
        method="visible color and contour guided 2D similarity search; translation, rotation and uniform scale",
        enabled=c["enabled"],
        alignment_passed=True,
        quality_diagnostics_passed=passed,
        selection_passed=True,
        selected_candidate_index=source_index,
        selected_candidate_score=sam_score,
        selected_description=(selection.get("candidate_provenance") or [None] * len(masks))[idx],
        selected_bbox_metrics=bbox,
        best=best_info,
        candidates=len(scores),
        stable_visible=info,
        coverage_original=coverage,
        coverage_stable=stable_cov,
        before=metrics(mask),
        after=metrics(aligned),
        selected_source="aligned_complete_object",
        hybrid_fallback=False,
        source_image_size=list(size),
        canvas_size=[rgba.shape[1], rgba.shape[0]],
        crop_xyxy=box,
        raw_to_original=matrix.tolist(),
        original_to_raw=np.linalg.inv(matrix).tolist(),
        original_to_canvas=orig_to_canvas.tolist(),
        original_to_crop=(canvas_to_crop @ orig_to_canvas).tolist(),
        crop_to_original=np.linalg.inv(canvas_to_crop @ orig_to_canvas).tolist(),
        artifacts={p.name: sha(p) for p in out.iterdir() if p.suffix == ".png"},
    )
    write_json(out / "alignment.json", record)
    if not passed:
        print(
            f"ALIGNMENT_QC_FAILED {cid}: coverage={coverage:.3f}, stable={stable_cov:.3f}; diagnostics saved",
            flush=True,
        )
