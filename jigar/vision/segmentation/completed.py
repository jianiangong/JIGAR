from pathlib import Path
import numpy as np

DEFAULTS = dict(policy="two_round", max_extra_alignments=2, mask_dedup_iou=0.95)


def options(cfg):
    c = {**DEFAULTS, **cfg.get("completed_segmentation", {})}
    if c["policy"] not in ("two_round", "legacy"):
        raise ValueError("completed_segmentation.policy must be two_round or legacy")
    n = c["max_extra_alignments"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("max_extra_alignments must be a positive integer")
    t = c["mask_dedup_iou"]
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not np.isfinite(t) or not 0 < t <= 1:
        raise ValueError("mask_dedup_iou must be in (0,1]")
    return c


def duplicate(mask, others, threshold):
    for other in others:
        union = np.count_nonzero(mask | other)
        if union and np.count_nonzero(mask & other) / union >= threshold:
            return True
    return False


def segment(model, image, description, cfg, *, previous_masks=()):
    from PIL import Image
    from .sam3 import (
        SegmentResult,
        ensure_uint8_mask,
        normalized_bbox_to_pixel_bbox,
        parse_bbox_2d_value,
    )

    c = options(cfg)
    second = cfg.get("_completed_segmentation_round") == 2
    keys = ["description_2", "description_3", "soft_description"] if second else ["description_1"]
    limit = c["max_extra_alignments"] if second else 1
    im = Image.open(image).convert("RGB")
    shape = (im.height, im.width)
    model.set_image(im)
    bbox = normalized_bbox_to_pixel_bbox(parse_bbox_2d_value(description.get("object_bbox_2d")), shape)
    if bbox is None:
        raise ValueError("A valid VLM object_bbox_2d is required")
    kept = []
    scores_out = []
    provenance = []
    attempts = []
    prompts = {}
    for key in keys:
        prompt = description.get(key, "").strip()
        if not prompt:
            attempts.append(dict(key=key, skipped="missing_description"))
            continue
        prompts[key] = prompt
        with model.autocast_context():
            model.processor.reset_all_prompts(model.inference_state)
            model.processor.set_confidence_threshold(0.0, model.inference_state)
            state = model.processor.set_text_prompt(state=model.inference_state, prompt=prompt)
        masks, scores = state.get("masks"), state.get("scores")
        count = 0 if masks is None else len(masks)
        attempt = dict(key=key, text=prompt, raw_candidates=count, duplicate_masks=0, selected=0)
        attempts.append(attempt)
        if not count:
            continue
        if scores is None:
            raise ValueError("SAM candidate scores are missing")
        values = scores.detach().float().cpu().numpy().reshape(-1)
        if len(values) != count:
            raise ValueError("SAM candidate mask/score counts differ")
        attempt["max_score"] = (
            float(np.max(values[np.isfinite(values)])) if np.isfinite(values).any() else None
        )
        if len(kept) >= limit:
            attempt["skipped_selection"] = "alignment_budget_filled"
            continue
        for idx in np.argsort(-values, kind="stable"):
            score = float(values[idx])
            if not np.isfinite(score):
                continue
            mask = masks[int(idx)].detach().cpu().numpy().squeeze() > 0
            if mask.shape != shape:
                raise ValueError("SAM mask canvas mismatch")
            if not mask.any():
                continue
            if duplicate(mask, [*previous_masks, *kept], c["mask_dedup_iou"]):
                attempt["duplicate_masks"] += 1
                continue
            provenance.append(
                dict(
                    archive_index=len(kept),
                    description_key=key,
                    text=prompt,
                    sam_index=int(idx),
                    score=score,
                )
            )
            kept.append(mask)
            scores_out.append(score)
            attempt["selected"] += 1
            if len(kept) >= limit:
                break
    packed = np.stack(kept) if kept else np.zeros((0, *shape), bool)
    selection = dict(
        rejected=not bool(kept),
        description_policy="specific_two_round",
        round=2 if second else 1,
        candidate_order="description_priority_then_score",
        candidate_provenance=provenance,
        prompt_attempts=attempts,
        confidence_threshold=None,
        score_role="ranking_only",
        text_deduplication=False,
        mask_dedup_iou=c["mask_dedup_iou"],
        max_alignments=limit,
        candidate_count=sum(a.get("raw_candidates", 0) for a in attempts),
        retained_candidate_count=len(kept),
        selection_pending_alignment=True,
        spatial_filter_applied=False,
        raw_vlm_bbox=list(bbox),
        preview_only=True,
        final_selection_stage="align_inpaint",
    )
    return SegmentResult(
        masks={"object": ensure_uint8_mask(packed[0]) if len(packed) else np.zeros(shape, np.uint8)},
        prompts=prompts,
        object_selection=selection,
        candidate_masks=packed,
        candidate_scores=np.asarray(scores_out, np.float32),
        candidate_indices=np.arange(len(kept), dtype=np.int64),
    )
