#!/usr/bin/env python3


from __future__ import annotations

import json
import os
import re
import shutil
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image, ImageFilter
import torch

import sam3
from sam3 import build_sam3_image_model
from .processor import JIGARSam3Processor


ORIGINAL_HAND_OBJECT_GAP_FILL_PIXELS = 5
DESCRIPTION_KEY_RE = re.compile(r"description_(\d+)")


def parse_legacy_line_description(description: str) -> dict[str, str]:
    parsed = {}
    for line in description.strip().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip().rstrip("..;;,,")
        if (value or key == "recommended_description_key") and (
            DESCRIPTION_KEY_RE.fullmatch(key)
            or key
            in {
                "object",
                "soft_description",
                "occluded_part",
                "recommended_description_key",
                "hand_bbox_2d",
                "object_bbox_2d",
                "union_bbox_2d",
            }
        ):
            parsed[key] = value
    return parsed


def normalize_vlm_description(description) -> dict[str, str]:
    if isinstance(description, dict):
        return {
            str(key).strip(): str(value).strip()
            for key, value in description.items()
            if str(key).strip()
            and (str(value).strip() or str(key).strip() == "recommended_description_key")
        }
    if isinstance(description, str):
        description = description.strip()
        if description.startswith("ERROR:"):
            return {}
        return parse_legacy_line_description(description)
    return {}


def load_vlm_description(path: str) -> dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    description = normalize_vlm_description(data.get("description", data))
    if not build_object_prompts(description, "main_object"):
        raise ValueError(f"No usable object description in {path}")
    return description


def sort_description_keys(keys: Iterable[str]) -> list[str]:
    def key_order(key: str) -> tuple[int, int | str]:
        match = DESCRIPTION_KEY_RE.fullmatch(key)
        if match:
            return (0, int(match.group(1)))
        if key == "object":
            return (1, 0)
        return (2, key)

    return sorted(keys, key=key_order)


def build_object_prompts(description: dict[str, str], mode: str) -> list[tuple[str, str]]:
    _ = mode
    prompts = [
        (key, description[key])
        for key in sort_description_keys(description.keys())
        if DESCRIPTION_KEY_RE.fullmatch(key)
    ]
    if prompts:
        return prompts
    if description.get("object"):
        return [("description_1", description["object"])]
    return []


def build_hand_prompts(
    hand_prompt: str, include_fingers: bool, fingers_prompt: str
) -> list[tuple[str, str]]:
    prompts = [("hand", hand_prompt)]
    if include_fingers:
        prompts.append(("fingers", fingers_prompt))
    return prompts


def ensure_uint8_mask(mask: np.ndarray) -> np.ndarray:
    if mask.dtype == np.bool_:
        return mask.astype(np.uint8) * 255
    return (mask > 0).astype(np.uint8) * 255


def union_masks(masks: Iterable[np.ndarray], shape: tuple[int, int] | None = None) -> np.ndarray:
    masks = list(masks)
    if not masks:
        if shape is None:
            raise ValueError("shape is required when unioning zero masks")
        return np.zeros(shape, dtype=np.uint8)
    merged = np.zeros(masks[0].shape, dtype=bool)
    for mask in masks:
        merged |= mask > 0
    return ensure_uint8_mask(merged)


def binary_distance_to_mask_within(mask: np.ndarray, max_distance: int) -> np.ndarray:
    mask_bool = mask > 0
    limit = max(0, int(max_distance))
    unreachable = limit + 1
    distances = np.full(mask_bool.shape, unreachable, dtype=np.int16)
    if not np.any(mask_bool):
        return distances

    reached = mask_bool.copy()
    distances[reached] = 0
    for distance in range(1, limit + 1):
        reached = dilate_mask(reached, 1) > 0
        new_pixels = reached & (distances == unreachable)
        if not np.any(new_pixels):
            break
        distances[new_pixels] = distance
    return distances


def fill_inter_mask_gaps(
    first_mask: np.ndarray,
    second_mask: np.ndarray,
    *,
    max_gap_pixels: int,
) -> tuple[np.ndarray, dict[str, object]]:
    merged = union_masks([first_mask, second_mask])
    gap = max(0, int(max_gap_pixels))
    merge_info = {
        "strategy": "fill_background_pixels_between_masks_within_gap",
        "max_gap_pixels": gap,
        "filled_pixels": 0,
    }
    if gap <= 0 or not np.any(first_mask > 0) or not np.any(second_mask > 0):
        return merged, merge_info

    max_distance = gap + 1
    first_distances = binary_distance_to_mask_within(first_mask, max_distance)
    second_distances = binary_distance_to_mask_within(second_mask, max_distance)
    distance_sum = first_distances.astype(np.int32) + second_distances.astype(np.int32)
    bridge = (merged == 0) & (distance_sum <= max_distance)
    merge_info["filled_pixels"] = int(np.count_nonzero(bridge))
    return ensure_uint8_mask((merged > 0) | bridge), merge_info


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    mask_uint8 = ensure_uint8_mask(mask)
    if radius <= 0:
        return mask_uint8
    size = radius * 2 + 1
    return np.array(Image.fromarray(mask_uint8).filter(ImageFilter.MaxFilter(size=size)), dtype=np.uint8)


def resize_mask_to_shape(mask: np.ndarray, image_shape: tuple[int, int], label: str) -> np.ndarray:
    mask_uint8 = ensure_uint8_mask(mask)
    if mask_uint8.shape == image_shape:
        return mask_uint8

    height, width = image_shape
    resample_nearest = getattr(Image, "Resampling", Image).NEAREST
    resized = Image.fromarray(mask_uint8).resize((width, height), resample=resample_nearest)
    print(f"[warn] Resized {label} mask from {mask_uint8.shape} to {image_shape}.")
    return ensure_uint8_mask(np.array(resized, dtype=np.uint8))


BBOX_EXPANSION_FRACTION = 0.15
BBOX_INSIDE_THRESHOLD = 0.85


def parse_bbox_2d_value(value) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        numbers = value
    else:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", str(value))
    if len(numbers) < 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in numbers[:4]]
    except Exception:
        return None
    x1 = max(0.0, min(1000.0, x1))
    y1 = max(0.0, min(1000.0, y1))
    x2 = max(0.0, min(1000.0, x2))
    y2 = max(0.0, min(1000.0, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def union_bbox_2d_values(first, second) -> list[int] | None:
    box_a = parse_bbox_2d_value(first)
    box_b = parse_bbox_2d_value(second)
    if box_a is None or box_b is None:
        return None
    return [
        min(box_a[0], box_b[0]),
        min(box_a[1], box_b[1]),
        max(box_a[2], box_b[2]),
        max(box_a[3], box_b[3]),
    ]


def normalized_bbox_to_pixel_bbox(
    bbox_2d: list[int] | None, image_shape: tuple[int, int]
) -> tuple[int, int, int, int] | None:
    if bbox_2d is None:
        return None
    height, width = image_shape
    if width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = bbox_2d
    px1 = int(round(x1 / 1000.0 * width))
    py1 = int(round(y1 / 1000.0 * height))
    px2 = int(round(x2 / 1000.0 * width))
    py2 = int(round(y2 / 1000.0 * height))
    px1 = max(0, min(width - 1, px1))
    py1 = max(0, min(height - 1, py1))
    px2 = max(0, min(width, px2))
    py2 = max(0, min(height, py2))
    if px2 <= px1 or py2 <= py1:
        return None
    return px1, py1, px2, py2


def expand_pixel_bbox(
    bbox: tuple[int, int, int, int] | None,
    image_shape: tuple[int, int],
    fraction: float = BBOX_EXPANSION_FRACTION,
) -> tuple[int, int, int, int] | None:
    if bbox is None:
        return None
    height, width = image_shape
    x1, y1, x2, y2 = bbox
    pad_x = int(round((x2 - x1) * float(fraction)))
    pad_y = int(round((y2 - y1) * float(fraction)))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def pixel_bbox_to_mask(
    bbox: tuple[int, int, int, int] | None, image_shape: tuple[int, int]
) -> np.ndarray | None:
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    mask = np.zeros(image_shape, dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return mask


def bbox_constraint_masks_from_description(
    description: dict[str, str],
    image_shape: tuple[int, int],
    expansion_fraction: float = BBOX_EXPANSION_FRACTION,
) -> dict[str, object]:
    hand_bbox = parse_bbox_2d_value(description.get("hand_bbox_2d"))
    object_bbox = parse_bbox_2d_value(description.get("object_bbox_2d"))
    union_bbox = parse_bbox_2d_value(description.get("union_bbox_2d")) or union_bbox_2d_values(
        hand_bbox, object_bbox
    )

    hand_source = hand_bbox or union_bbox
    object_source = object_bbox or union_bbox
    union_source = union_bbox or union_bbox_2d_values(hand_source, object_source)

    result: dict[str, object] = {
        "available": False,
        "expansion_fraction": float(expansion_fraction),
        "normalized": {
            "hand_bbox_2d": hand_bbox,
            "object_bbox_2d": object_bbox,
            "union_bbox_2d": union_source,
        },
        "pixel_bboxes": {},
    }
    for key, source in (("hand", hand_source), ("object", object_source), ("union", union_source)):
        pixel = normalized_bbox_to_pixel_bbox(source, image_shape)
        expanded = expand_pixel_bbox(pixel, image_shape, expansion_fraction)
        result["pixel_bboxes"][key] = {"raw": pixel, "expanded": expanded}
        mask = pixel_bbox_to_mask(expanded, image_shape)
        if mask is not None:
            result[f"{key}_mask"] = mask
            result["available"] = True
    return result


def mask_inside_bbox_ratio(mask: np.ndarray, bbox_mask: np.ndarray | None) -> float | None:
    if bbox_mask is None:
        return None
    mask_bool = ensure_uint8_mask(mask) > 0
    area = int(np.count_nonzero(mask_bool))
    if area <= 0:
        return 0.0
    bbox_bool = resize_mask_to_shape(bbox_mask, mask_bool.shape, "bbox constraint") > 0
    inside = int(np.count_nonzero(mask_bool & bbox_bool))
    return float(inside) / float(area)


def mask_intersects_bbox(mask: np.ndarray, bbox_mask: np.ndarray | None) -> bool | None:
    if bbox_mask is None:
        return None
    mask_bool = ensure_uint8_mask(mask) > 0
    bbox_bool = resize_mask_to_shape(bbox_mask, mask_bool.shape, "bbox intersect constraint") > 0
    return bool(np.any(mask_bool & bbox_bool))


def mask_bbox_area_ratio(
    mask: np.ndarray, reference_bbox: tuple[int, int, int, int]
) -> tuple[float, list[int]]:

    x0, y0, x1, y1 = reference_bbox
    area = (x1 - x0) * (y1 - y0)
    if area <= 0:
        raise ValueError("Reference object bbox must have positive area")
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return 0.0, [0, 0, 0, 0]
    box = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
    return (box[2] - box[0]) * (box[3] - box[1]) / area, box


def mask_satisfies_bbox_constraints(
    mask: np.ndarray,
    *,
    target_bbox_mask: np.ndarray | None = None,
    intersect_bbox_mask: np.ndarray | None = None,
    inside_threshold: float = BBOX_INSIDE_THRESHOLD,
) -> tuple[bool, dict[str, object]]:
    info: dict[str, object] = {}
    if target_bbox_mask is not None:
        inside_ratio = mask_inside_bbox_ratio(mask, target_bbox_mask)
        info["bbox_inside_ratio"] = inside_ratio
        info["bbox_inside_threshold"] = float(inside_threshold)
        if inside_ratio is None or inside_ratio < float(inside_threshold):
            info["bbox_rejection_reason"] = "inside_ratio_below_threshold"
            return False, info
    if intersect_bbox_mask is not None:
        intersects = mask_intersects_bbox(mask, intersect_bbox_mask)
        info["bbox_intersects_counterpart"] = intersects
        if not intersects:
            info["bbox_rejection_reason"] = "no_intersection_with_counterpart_bbox"
            return False, info
    return True, info


def load_mask(
    mask_path: str, image_shape: tuple[int, int] | None = None, label: str = "reference"
) -> np.ndarray:
    mask = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
    mask = ensure_uint8_mask(mask)
    if image_shape is not None:
        mask = resize_mask_to_shape(mask, image_shape, label)
    return mask


def mask_touches_reference_with_gap(
    mask: np.ndarray,
    reference_mask: np.ndarray,
    *,
    max_gap_pixels: int,
) -> bool:
    mask_uint8 = ensure_uint8_mask(mask)
    reference_uint8 = ensure_uint8_mask(reference_mask)
    if not np.any(mask_uint8 > 0) or not np.any(reference_uint8 > 0):
        return False
    expanded_reference = dilate_mask(reference_uint8, max(0, int(max_gap_pixels)))
    return bool(np.any((mask_uint8 > 0) & (expanded_reference > 0)))


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    mask_bool = mask > 0
    try:
        import cv2

        num_labels, labels = cv2.connectedComponents(mask_bool.astype(np.uint8), connectivity=8)
        return labels.astype(np.int32), int(num_labels - 1)
    except Exception:
        pass

    height, width = mask_bool.shape
    labels = np.zeros((height, width), dtype=np.int32)
    current_label = 0
    ys, xs = np.nonzero(mask_bool)
    for start_y, start_x in zip(ys, xs):
        if labels[start_y, start_x] != 0:
            continue
        current_label += 1
        stack = [(int(start_y), int(start_x))]
        labels[start_y, start_x] = current_label
        while stack:
            y, x = stack.pop()
            for ny in range(max(0, y - 1), min(height, y + 2)):
                for nx in range(max(0, x - 1), min(width, x + 2)):
                    if labels[ny, nx] == 0 and mask_bool[ny, nx]:
                        labels[ny, nx] = current_label
                        stack.append((ny, nx))
    return labels, current_label


def component_labels_connected_to_main(
    component_labels: np.ndarray,
    component_count: int,
    main_mask: np.ndarray,
) -> np.ndarray:
    if component_count <= 0:
        return np.array([], dtype=np.int32)

    labels_touching_main = np.unique(component_labels[main_mask > 0])
    labels_touching_main = labels_touching_main[labels_touching_main > 0]
    return labels_touching_main.astype(np.int32)


def merge_connected_prompt_masks(
    main_key: str,
    part_masks: dict[str, np.ndarray],
    *,
    image_shape: tuple[int, int],
    max_gap_pixels: int,
    part_scores: dict[str, float | None] | None = None,
    auxiliary_score_threshold: float = 0.1,
) -> tuple[np.ndarray, dict[str, object]]:
    main_mask = part_masks.get(main_key)
    if main_mask is None:
        main_mask = np.zeros(image_shape, dtype=np.uint8)

    part_scores = part_scores or {}
    accepted_masks = {main_key: ensure_uint8_mask(main_mask)}
    merge_info = {
        "merged": [],
        "skipped": [],
        "scores": {key: part_scores.get(key) for key in part_masks},
        "auxiliary_score_threshold": auxiliary_score_threshold,
        "max_gap_pixels": max_gap_pixels,
        "strategy": "all_gap_connected_components_touching_main",
    }
    for key, mask in part_masks.items():
        if key == main_key:
            continue
        score = part_scores.get(key)
        if score is None or score < auxiliary_score_threshold:
            merge_info["skipped"].append(
                {
                    "key": key,
                    "reason": "low_score",
                    "score": score,
                }
            )
            print(
                f"Skipped merging '{key}' with '{main_key}': "
                f"score={score} < {auxiliary_score_threshold}."
            )
            continue
        accepted_masks[key] = ensure_uint8_mask(mask)

    raw_union = union_masks(accepted_masks.values(), shape=image_shape)
    gap_union = dilate_mask(raw_union, max_gap_pixels)
    component_labels, component_count = connected_components(gap_union)
    selected_labels = component_labels_connected_to_main(
        component_labels,
        component_count,
        ensure_uint8_mask(main_mask),
    )

    if selected_labels.size == 0:
        merge_info["merged"] = [main_key]
        for key in accepted_masks:
            if key != main_key:
                merge_info["skipped"].append(
                    {
                        "key": key,
                        "reason": "not_connected_to_main_component",
                        "score": part_scores.get(key),
                    }
                )
        print(f"No connected component containing '{main_key}' found; using main mask only.")
        return ensure_uint8_mask(main_mask), merge_info

    selected_component = np.isin(component_labels, selected_labels)
    merged = ensure_uint8_mask((raw_union > 0) & selected_component)
    for key, mask in accepted_masks.items():
        if np.any((mask > 0) & selected_component):
            merge_info["merged"].append(key)
            if key != main_key:
                print(
                    f"Merged '{key}' with '{main_key}' in a main-connected component within gap <= {max_gap_pixels} px."
                )
        elif key != main_key:
            merge_info["skipped"].append(
                {
                    "key": key,
                    "reason": "not_connected",
                    "score": part_scores.get(key),
                }
            )
            print(f"Skipped merging '{key}' with '{main_key}': gap > {max_gap_pixels} px or empty mask.")
    return merged, merge_info


def subtract_mask(mask: np.ndarray, remove: np.ndarray) -> np.ndarray:
    return ensure_uint8_mask((mask > 0) & ~(remove > 0))


def foreground_mask_from_image(
    image: Image.Image,
    *,
    mode: str = "auto",
    alpha_threshold: int = 1,
    background_threshold: int = 250,
) -> np.ndarray:
    if mode not in {"auto", "alpha", "non_white"}:
        raise ValueError(f"Invalid foreground mode: {mode}")

    has_alpha = image.mode in {"RGBA", "LA"} or ("transparency" in image.info)
    if mode == "alpha" or (mode == "auto" and has_alpha):
        rgba = image.convert("RGBA")
        alpha = np.array(rgba.getchannel("A"), dtype=np.uint8)
        return ensure_uint8_mask(alpha >= int(alpha_threshold))

    if mode == "auto":
        print("[warn] Input has no alpha channel; falling back to non-white foreground.")

    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    foreground = np.any(rgb < int(background_threshold), axis=2)
    return ensure_uint8_mask(foreground)


def save_mask(mask_uint8: np.ndarray, output_mask_path: str) -> None:
    os.makedirs(os.path.dirname(output_mask_path), exist_ok=True)
    Image.fromarray(ensure_uint8_mask(mask_uint8)).save(output_mask_path)


def save_mask_and_rgba(
    image: Image.Image,
    mask_uint8: np.ndarray,
    output_mask_path: str,
    output_rgba_path: str,
) -> None:
    mask_uint8 = ensure_uint8_mask(mask_uint8)
    save_mask(mask_uint8, output_mask_path)
    rgb_np = np.array(image.convert("RGB"), dtype=np.uint8)
    rgba_np = np.dstack([rgb_np, mask_uint8])
    Image.fromarray(rgba_np, mode="RGBA").save(output_rgba_path)


def format_score_for_filename(score: float | None) -> str:
    if score is None:
        return "none"
    return f"{float(score):.4f}"


def clear_output_dir(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


@dataclass
class SegmentResult:
    masks: dict[str, np.ndarray]
    prompts: dict[str, str]
    part_masks: dict[str, np.ndarray] | None = None
    part_scores: dict[str, float | None] | None = None
    merge_info: dict[str, dict[str, object]] | None = None
    object_selection: dict[str, object] | None = None
    candidate_masks: np.ndarray | None = None
    candidate_scores: np.ndarray | None = None
    candidate_indices: np.ndarray | None = None


class SAM3Segmenter:
    def __init__(
        self,
        *,
        confidence_threshold: float | None = None,
        fallback_threshold: float | None = None,
        fallback_top_k: int | None = None,
        device_type: str = "cuda",
    ) -> None:
        _ = confidence_threshold, fallback_threshold, fallback_top_k
        self.device_type = device_type

        sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
        bpe_path = os.path.join(sam3_root, "assets", "bpe_simple_vocab_16e6.txt.gz")
        print(f"Loading SAM3 model with BPE: {bpe_path}")
        self.model = build_sam3_image_model(bpe_path=bpe_path)
        self.processor = JIGARSam3Processor(self.model, confidence_threshold=0.0)
        self.inference_state = None

    def autocast_context(self):
        if self.device_type == "cuda" and torch.cuda.is_available():
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def set_image(self, image: Image.Image) -> None:
        with self.autocast_context():
            self.inference_state = self.processor.set_image(image.convert("RGB"))

    def segment_prompt(
        self,
        prompt: str,
        *,
        is_main_prompt: bool,
        main_score_threshold: float,
        reference_mask: np.ndarray | None = None,
        reference_gap_pixels: int = 10,
        candidate_constraint_mask: np.ndarray | None = None,
        target_bbox_mask: np.ndarray | None = None,
        intersect_bbox_mask: np.ndarray | None = None,
        bbox_inside_threshold: float = BBOX_INSIDE_THRESHOLD,
    ) -> tuple[np.ndarray, float | None, dict[str, object]] | None:
        if self.inference_state is None:
            raise RuntimeError("set_image() must be called before segment_prompt().")

        with self.autocast_context():
            return self._select_prompt_mask(
                prompt,
                is_main_prompt=is_main_prompt,
                main_score_threshold=main_score_threshold,
                reference_mask=reference_mask,
                reference_gap_pixels=reference_gap_pixels,
                candidate_constraint_mask=candidate_constraint_mask,
                target_bbox_mask=target_bbox_mask,
                intersect_bbox_mask=intersect_bbox_mask,
                bbox_inside_threshold=bbox_inside_threshold,
            )

    def _select_prompt_mask(
        self,
        prompt: str,
        *,
        is_main_prompt: bool,
        main_score_threshold: float,
        reference_mask: np.ndarray | None = None,
        reference_gap_pixels: int = 10,
        candidate_constraint_mask: np.ndarray | None = None,
        target_bbox_mask: np.ndarray | None = None,
        intersect_bbox_mask: np.ndarray | None = None,
        bbox_inside_threshold: float = BBOX_INSIDE_THRESHOLD,
    ) -> tuple[np.ndarray, float | None, dict[str, object]] | None:
        self.processor.reset_all_prompts(self.inference_state)
        self.processor.set_confidence_threshold(0.0, self.inference_state)
        state = self.processor.set_text_prompt(state=self.inference_state, prompt=prompt)

        masks = state.get("masks")
        scores = state.get("scores")

        if masks is None or masks.shape[0] == 0:
            return None

        masks_np = masks.squeeze(1).detach().cpu().numpy().astype(bool)
        image_shape = masks_np.shape[1:]
        if candidate_constraint_mask is not None:
            constraint = resize_mask_to_shape(
                candidate_constraint_mask, image_shape, "candidate constraint"
            )
            masks_np = masks_np & (constraint > 0)

        if scores is not None and scores.numel() > 0:
            scores_np = scores.detach().float().cpu().numpy().astype(np.float32).reshape(-1)
            if scores_np.shape[0] != masks_np.shape[0]:
                print(
                    f"[warn] Score count ({scores_np.shape[0]}) does not match mask count "
                    f"({masks_np.shape[0]}) for prompt '{prompt}'; aligning by first masks."
                )
                count = min(scores_np.shape[0], masks_np.shape[0])
                scores_np = scores_np[:count]
                masks_np = masks_np[:count]
            order = sorted(range(len(scores_np)), key=lambda idx: float(scores_np[idx]), reverse=True)
        else:
            scores_np = None
            order = list(range(masks_np.shape[0]))

        if not order:
            print(f"No usable masks left for prompt '{prompt}' after aligning SAM3 scores and masks.")
            return None

        prompt_role = "main" if is_main_prompt else "auxiliary"
        bbox_filter_used = target_bbox_mask is not None or intersect_bbox_mask is not None
        selection_info = {
            "prompt": prompt,
            "prompt_role": prompt_role,
            "candidate_count": int(masks_np.shape[0]),
            "main_score_threshold": main_score_threshold,
            "bbox_filter_used": bool(bbox_filter_used),
        }

        reference = (
            resize_mask_to_shape(reference_mask, image_shape, "reference")
            if reference_mask is not None
            else None
        )
        if reference is not None or bbox_filter_used:
            bbox_rejections = 0
            reference_rejections = 0
            last_bbox_info: dict[str, object] = {}
            for rank, selected_idx in enumerate(order, start=1):
                selected_score = float(scores_np[selected_idx]) if scores_np is not None else None
                selected_mask = ensure_uint8_mask(masks_np[selected_idx])
                bbox_ok, bbox_info = mask_satisfies_bbox_constraints(
                    selected_mask,
                    target_bbox_mask=target_bbox_mask,
                    intersect_bbox_mask=intersect_bbox_mask,
                    inside_threshold=bbox_inside_threshold,
                )
                last_bbox_info = bbox_info
                if not bbox_ok:
                    bbox_rejections += 1
                    continue
                if reference is not None and not mask_touches_reference_with_gap(
                    selected_mask,
                    reference,
                    max_gap_pixels=reference_gap_pixels,
                ):
                    reference_rejections += 1
                    continue
                selection_info.update(
                    {
                        "strategy": (
                            "score_desc_first_bbox_and_reference_candidate"
                            if reference is not None and bbox_filter_used
                            else "score_desc_first_bbox_candidate"
                            if bbox_filter_used
                            else "score_desc_first_reference_adjacent"
                        ),
                        "selected_index": int(selected_idx),
                        "selected_rank": int(rank),
                        "selected_score": selected_score,
                        "reference_gap_pixels": int(reference_gap_pixels)
                        if reference is not None
                        else None,
                        "fallback": False,
                    }
                )
                selection_info.update(bbox_info)
                score_text = "none" if selected_score is None else f"{selected_score:.4f}"
                print(
                    f"Selected constrained mask for {prompt_role} prompt '{prompt}': "
                    f"index={selected_idx}, score={score_text}, rank={rank}/{len(order)}"
                )
                return selected_mask, selected_score, selection_info

            selected_idx = int(order[0])
            selected_score = float(scores_np[selected_idx]) if scores_np is not None else None
            fallback_reason = (
                "no_candidate_satisfies_bbox_constraints"
                if bbox_filter_used and bbox_rejections > 0
                else "no_candidate_adjacent_to_reference"
            )
            selection_info.update(
                {
                    "strategy": (
                        "score_desc_first_bbox_and_reference_candidate"
                        if reference is not None and bbox_filter_used
                        else "score_desc_first_bbox_candidate"
                        if bbox_filter_used
                        else "score_desc_first_reference_adjacent"
                    ),
                    "selected_index": selected_idx,
                    "selected_rank": 1,
                    "selected_score": selected_score,
                    "reference_gap_pixels": int(reference_gap_pixels) if reference is not None else None,
                    "fallback": True,
                    "fallback_reason": fallback_reason,
                    "bbox_rejections": bbox_rejections,
                    "reference_rejections": reference_rejections,
                }
            )
            selection_info.update(last_bbox_info)
            score_text = "none" if selected_score is None else f"{selected_score:.4f}"
            print(
                f"No constrained mask found for {prompt_role} prompt '{prompt}'; "
                f"falling back to top score index={selected_idx}, score={score_text}, count={len(order)}"
            )
            return ensure_uint8_mask(masks_np[selected_idx]), selected_score, selection_info

        selected_idx = int(order[0])
        selected_score = float(scores_np[selected_idx]) if scores_np is not None else None
        selection_info.update(
            {
                "strategy": "top_score" if scores_np is not None else "first_mask_no_scores",
                "selected_index": selected_idx,
                "selected_rank": 1,
                "selected_score": selected_score,
                "fallback": False,
            }
        )
        if scores_np is not None:
            print(
                f"Selected top1 mask for {prompt_role} prompt '{prompt}': "
                f"index={selected_idx}, score={selected_score:.4f}, count={len(scores_np)}"
            )
        else:
            print(f"Selected first mask for '{prompt}' because SAM3 returned no scores.")

        return ensure_uint8_mask(masks_np[selected_idx]), selected_score, selection_info

    def segment_prompt_parts(
        self,
        prompts: list[tuple[str, str]],
        *,
        image_shape: tuple[int, int],
        main_key: str,
        main_score_threshold: float,
        reference_masks: dict[str, np.ndarray] | None = None,
        reference_gap_pixels: int = 10,
        candidate_constraint_mask: np.ndarray | None = None,
        target_bbox_mask: np.ndarray | None = None,
        intersect_bbox_mask: np.ndarray | None = None,
        bbox_inside_threshold: float = BBOX_INSIDE_THRESHOLD,
    ) -> tuple[dict[str, np.ndarray], dict[str, float | None], dict[str, dict[str, object]]]:
        part_masks = {}
        part_scores = {}
        selection_info = {}
        reference_masks = reference_masks or {}
        for key, prompt in prompts:
            print(f"Processing {key} prompt: '{prompt}'")
            result = self.segment_prompt(
                prompt,
                is_main_prompt=(key == main_key),
                main_score_threshold=main_score_threshold,
                reference_mask=reference_masks.get(key),
                reference_gap_pixels=reference_gap_pixels,
                candidate_constraint_mask=candidate_constraint_mask,
                target_bbox_mask=target_bbox_mask,
                intersect_bbox_mask=intersect_bbox_mask,
                bbox_inside_threshold=bbox_inside_threshold,
            )
            if result is None:
                print(f"No masks found for {key} prompt '{prompt}', using empty mask.")
                mask = np.zeros(image_shape, dtype=np.uint8)
                score = None
                info = {
                    "prompt": prompt,
                    "prompt_role": "main" if key == main_key else "auxiliary",
                    "strategy": "no_masks_empty",
                    "candidate_count": 0,
                    "selected_score": None,
                }
            else:
                mask, score, info = result
            part_masks[key] = mask
            part_scores[key] = score
            selection_info[key] = info
        return part_masks, part_scores, selection_info

    def segment_prompts_union(
        self,
        prompts: list[tuple[str, str]],
        *,
        image_shape: tuple[int, int],
        main_key: str,
        max_merge_gap_pixels: int,
        main_score_threshold: float,
        auxiliary_score_threshold: float,
        reference_masks: dict[str, np.ndarray] | None = None,
        reference_gap_pixels: int = 10,
        candidate_constraint_mask: np.ndarray | None = None,
        target_bbox_mask: np.ndarray | None = None,
        intersect_bbox_mask: np.ndarray | None = None,
        bbox_inside_threshold: float = BBOX_INSIDE_THRESHOLD,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float | None], dict[str, object]]:
        part_masks, part_scores, selection_info = self.segment_prompt_parts(
            prompts,
            image_shape=image_shape,
            main_key=main_key,
            main_score_threshold=main_score_threshold,
            reference_masks=reference_masks,
            reference_gap_pixels=reference_gap_pixels,
            candidate_constraint_mask=candidate_constraint_mask,
            target_bbox_mask=target_bbox_mask,
            intersect_bbox_mask=intersect_bbox_mask,
            bbox_inside_threshold=bbox_inside_threshold,
        )
        merged, merge_info = merge_connected_prompt_masks(
            main_key,
            part_masks,
            image_shape=image_shape,
            max_gap_pixels=max_merge_gap_pixels,
            part_scores=part_scores,
            auxiliary_score_threshold=auxiliary_score_threshold,
        )
        merge_info["prompt_selection"] = selection_info
        return merged, part_masks, part_scores, merge_info

    def segment_reference_filtered_prompt(
        self,
        prompt: str,
        *,
        prompt_key: str,
        image_shape: tuple[int, int],
        main_score_threshold: float,
        reference_mask: np.ndarray | None = None,
        reference_gap_pixels: int = 10,
        candidate_constraint_mask: np.ndarray | None = None,
        target_bbox_mask: np.ndarray | None = None,
        intersect_bbox_mask: np.ndarray | None = None,
        bbox_inside_threshold: float = BBOX_INSIDE_THRESHOLD,
        min_candidate_score: float | None = None,
        reference_bbox: tuple[int, int, int, int] | None = None,
        min_bbox_area_ratio: float = 0.0,
    ) -> tuple[np.ndarray | None, float | None, dict[str, object]]:
        if self.inference_state is None:
            raise RuntimeError("set_image() must be called before segment_reference_filtered_prompt().")

        with self.autocast_context():
            self.processor.reset_all_prompts(self.inference_state)
            self.processor.set_confidence_threshold(0.0, self.inference_state)
            state = self.processor.set_text_prompt(state=self.inference_state, prompt=prompt)

        masks = state.get("masks")
        scores = state.get("scores")
        bbox_filter_used = target_bbox_mask is not None or intersect_bbox_mask is not None
        selection_info = {
            "prompt": prompt,
            "prompt_key": prompt_key,
            "prompt_role": "object_candidate",
            "min_candidate_score": min_candidate_score,
            "reference_bbox": reference_bbox,
            "min_bbox_area_ratio": min_bbox_area_ratio,
            "main_score_threshold": main_score_threshold,
            "reference_gap_pixels": int(reference_gap_pixels) if reference_mask is not None else None,
            "requires_reference_adjacency": reference_mask is not None,
            "bbox_filter_used": bool(bbox_filter_used),
        }
        if masks is None or masks.shape[0] == 0:
            selection_info.update(
                {
                    "strategy": "no_masks_empty",
                    "candidate_count": 0,
                    "selected_score": None,
                    "selected_area": 0,
                    "rejected": True,
                    "rejection_reason": "no_masks",
                }
            )
            return None, None, selection_info

        masks_np = masks.squeeze(1).detach().cpu().numpy().astype(bool)
        if candidate_constraint_mask is not None:
            constraint = resize_mask_to_shape(
                candidate_constraint_mask, image_shape, "candidate constraint"
            )
            masks_np = masks_np & (constraint > 0)

        if scores is not None and scores.numel() > 0:
            scores_np = scores.detach().float().cpu().numpy().astype(np.float32).reshape(-1)
            if scores_np.shape[0] != masks_np.shape[0]:
                print(
                    f"[warn] Score count ({scores_np.shape[0]}) does not match mask count "
                    f"({masks_np.shape[0]}) for prompt '{prompt}'; aligning by first masks."
                )
                count = min(scores_np.shape[0], masks_np.shape[0])
                scores_np = scores_np[:count]
                masks_np = masks_np[:count]
            order = sorted(range(len(scores_np)), key=lambda idx: float(scores_np[idx]), reverse=True)
        else:
            scores_np = None
            order = list(range(masks_np.shape[0]))

        selection_info["candidate_count"] = int(masks_np.shape[0])
        if not order:
            selection_info.update(
                {
                    "strategy": "no_usable_masks_empty",
                    "selected_score": None,
                    "selected_area": 0,
                    "rejected": True,
                    "rejection_reason": "no_usable_masks",
                }
            )
            return None, None, selection_info

        reference = None
        if reference_mask is not None:
            reference = resize_mask_to_shape(reference_mask, image_shape, "reference")

        bbox_rejections = 0
        reference_rejections = 0
        score_rejections = 0
        area_rejections = 0
        last_bbox_info: dict[str, object] = {}
        for rank, selected_idx in enumerate(order, start=1):
            selected_score = float(scores_np[selected_idx]) if scores_np is not None else None
            selected_mask = ensure_uint8_mask(masks_np[selected_idx])
            selected_area = int(np.count_nonzero(selected_mask > 0))
            if min_candidate_score is not None and (
                selected_score is None
                or not np.isfinite(selected_score)
                or selected_score < min_candidate_score
            ):
                score_rejections += 1
                continue
            area_info = {}
            if reference_bbox is not None:
                ratio, box = mask_bbox_area_ratio(selected_mask, reference_bbox)
                area_info = dict(candidate_bbox=box, bbox_area_ratio=ratio)
                if ratio < min_bbox_area_ratio:
                    area_rejections += 1
                    continue
            bbox_ok, bbox_info = mask_satisfies_bbox_constraints(
                selected_mask,
                target_bbox_mask=target_bbox_mask,
                intersect_bbox_mask=intersect_bbox_mask,
                inside_threshold=bbox_inside_threshold,
            )
            last_bbox_info = bbox_info
            if not bbox_ok:
                bbox_rejections += 1
                continue
            if reference is not None and not mask_touches_reference_with_gap(
                selected_mask,
                reference,
                max_gap_pixels=reference_gap_pixels,
            ):
                reference_rejections += 1
                continue
            selection_info.update(
                {
                    "strategy": (
                        "score_desc_first_bbox_and_reference_candidate"
                        if reference is not None and bbox_filter_used
                        else "score_desc_first_bbox_candidate"
                        if bbox_filter_used
                        else "score_desc_first_reference_adjacent"
                        if reference is not None
                        else "top_score_no_reference"
                    ),
                    "selected_index": int(selected_idx),
                    "selected_rank": int(rank),
                    "selected_score": selected_score,
                    "selected_area": selected_area,
                    "rejected": False,
                }
            )
            selection_info.update(bbox_info)
            selection_info.update(area_info)
            score_text = "none" if selected_score is None else f"{selected_score:.4f}"
            print(
                f"Selected object candidate '{prompt_key}' prompt '{prompt}': "
                f"index={selected_idx}, score={score_text}, rank={rank}/{len(order)}, area={selected_area}"
            )
            return selected_mask, selected_score, selection_info

        top_idx = int(order[0])
        top_score = float(scores_np[top_idx]) if scores_np is not None else None
        rejection_reason = (
            "no_candidate_satisfies_bbox_constraints"
            if bbox_filter_used and bbox_rejections > 0
            else "no_candidate_adjacent_to_reference"
            if reference_rejections > 0
            else "no_candidate_satisfies_bbox_area"
            if area_rejections > 0
            else "no_candidate_meets_score_threshold"
        )
        selection_info.update(
            {
                "strategy": (
                    "strict_bbox_constraint_reject"
                    if bbox_filter_used and reference is None
                    else "strict_bbox_and_reference_reject"
                    if bbox_filter_used and reference is not None
                    else "strict_reference_adjacency_reject"
                ),
                "selected_score": None,
                "selected_area": 0,
                "top_index": top_idx,
                "top_score": top_score,
                "rejected": True,
                "rejection_reason": rejection_reason,
                "bbox_rejections": bbox_rejections,
                "reference_rejections": reference_rejections,
                "score_rejections": score_rejections,
                "bbox_area_rejections": area_rejections,
            }
        )
        selection_info.update(last_bbox_info)
        score_text = "none" if top_score is None else f"{top_score:.4f}"
        print(
            f"Rejected object candidate '{prompt_key}' prompt '{prompt}': "
            f"{rejection_reason}; top_score={score_text}"
        )
        return None, None, selection_info

    def segment_object_candidates_by_bbox_prompt_order(
        self,
        prompts: list[tuple[str, str]],
        *,
        image_shape: tuple[int, int],
        main_score_threshold: float,
        target_bbox_mask: np.ndarray,
        intersect_bbox_mask: np.ndarray,
        bbox_inside_threshold: float = BBOX_INSIDE_THRESHOLD,
        candidate_constraint_mask: np.ndarray | None = None,
        candidate_quality: dict[str, object] | None = None,
    ) -> tuple[
        np.ndarray, dict[str, np.ndarray], dict[str, float | None], dict[str, object], dict[str, object]
    ]:
        part_masks: dict[str, np.ndarray] = {}
        part_scores: dict[str, float | None] = {}
        prompt_selection: dict[str, dict[str, object]] = {}
        skipped: list[dict[str, object]] = []
        selected: dict[str, object] | None = None

        for key, prompt in prompts:
            if selected is not None:
                part_masks[key] = np.zeros(image_shape, dtype=np.uint8)
                part_scores[key] = None
                prompt_selection[key] = {
                    "prompt": prompt,
                    "prompt_key": key,
                    "strategy": "not_evaluated_after_bbox_candidate_selected",
                    "rejected": True,
                    "rejection_reason": "not_evaluated_after_selected_candidate",
                }
                skipped.append(
                    {
                        "key": key,
                        "reason": "not_evaluated_after_selected_candidate",
                        "score": None,
                        "area": 0,
                    }
                )
                continue

            print(f"Processing bbox-filtered object candidate {key}: '{prompt}'")
            mask, score, info = self.segment_reference_filtered_prompt(
                prompt,
                prompt_key=key,
                image_shape=image_shape,
                main_score_threshold=main_score_threshold,
                reference_mask=None,
                candidate_constraint_mask=candidate_constraint_mask,
                target_bbox_mask=target_bbox_mask,
                intersect_bbox_mask=intersect_bbox_mask,
                bbox_inside_threshold=bbox_inside_threshold,
                **(candidate_quality or {}),
            )
            if mask is None:
                mask = np.zeros(image_shape, dtype=np.uint8)
            mask = ensure_uint8_mask(mask)
            area = int(np.count_nonzero(mask > 0))
            part_masks[key] = mask
            part_scores[key] = score
            prompt_selection[key] = info
            if not info.get("rejected", False) and area > 0:
                selected = {"key": key, "prompt": prompt, "score": score, "area": area, "mask": mask}
            else:
                skipped.append(
                    {
                        "key": key,
                        "reason": info.get("rejection_reason", "no_selected_mask"),
                        "score": score,
                        "area": area,
                    }
                )

        if selected is not None:
            selected_key = str(selected["key"])
            object_mask = ensure_uint8_mask(selected["mask"])
            object_selection = {
                "strategy": "first_prompt_score_desc_bbox_constrained_candidate",
                "selected_key": selected_key,
                "selected_prompt": str(selected["prompt"]),
                "selected_score": selected["score"],
                "selected_area": int(selected["area"]),
                "candidate_count": len(prompts),
                "bbox_inside_threshold": float(bbox_inside_threshold),
            }
        else:
            object_mask = np.zeros(image_shape, dtype=np.uint8)
            object_selection = {
                "strategy": "first_prompt_score_desc_bbox_constrained_candidate",
                "selected_key": None,
                "selected_prompt": None,
                "selected_score": None,
                "selected_area": 0,
                "candidate_count": len(prompts),
                "bbox_inside_threshold": float(bbox_inside_threshold),
                "rejected": True,
                "rejection_reason": "no_bbox_constrained_object_candidate",
            }

        merge_info = {
            "strategy": object_selection["strategy"],
            "merged": [object_selection["selected_key"]]
            if object_selection["selected_key"] is not None
            else [],
            "skipped": skipped,
            "scores": part_scores,
            "selected_key": object_selection["selected_key"],
            "selected_prompt": object_selection["selected_prompt"],
            "selected_score": object_selection["selected_score"],
            "selected_area": object_selection["selected_area"],
            "candidate_count": len(prompts),
            "bbox_inside_threshold": float(bbox_inside_threshold),
            "prompt_selection": prompt_selection,
        }
        return object_mask, part_masks, part_scores, merge_info, object_selection

    def segment_object_candidates_by_area(
        self,
        prompts: list[tuple[str, str]],
        *,
        image_shape: tuple[int, int],
        main_score_threshold: float,
        reference_mask: np.ndarray | None = None,
        reference_gap_pixels: int = 10,
        candidate_constraint_mask: np.ndarray | None = None,
        candidate_quality: dict[str, object] | None = None,
    ) -> tuple[
        np.ndarray, dict[str, np.ndarray], dict[str, float | None], dict[str, object], dict[str, object]
    ]:
        part_masks: dict[str, np.ndarray] = {}
        part_scores: dict[str, float | None] = {}
        prompt_selection: dict[str, dict[str, object]] = {}
        accepted: list[dict[str, object]] = []

        for key, prompt in prompts:
            print(f"Processing object candidate {key}: '{prompt}'")
            mask, score, info = self.segment_reference_filtered_prompt(
                prompt,
                prompt_key=key,
                image_shape=image_shape,
                main_score_threshold=main_score_threshold,
                reference_mask=reference_mask,
                reference_gap_pixels=reference_gap_pixels,
                candidate_constraint_mask=candidate_constraint_mask,
                **(candidate_quality or {}),
            )
            if mask is None:
                mask = np.zeros(image_shape, dtype=np.uint8)
            mask = ensure_uint8_mask(mask)
            area = int(np.count_nonzero(mask > 0))
            part_masks[key] = mask
            part_scores[key] = score
            prompt_selection[key] = info
            if not info.get("rejected", False) and area > 0:
                accepted.append(
                    {
                        "key": key,
                        "prompt": prompt,
                        "score": score,
                        "area": area,
                        "mask": mask,
                    }
                )

        skipped = []
        if accepted:
            selected = max(
                accepted,
                key=lambda item: (
                    int(item["area"]),
                    float(item["score"]) if item["score"] is not None else -1.0,
                ),
            )
            selected_key = str(selected["key"])
            object_mask = ensure_uint8_mask(selected["mask"])
            for key, _prompt in prompts:
                if key == selected_key:
                    continue
                info = prompt_selection.get(key, {})
                skipped.append(
                    {
                        "key": key,
                        "reason": (
                            info.get("rejection_reason")
                            if info.get("rejected", False)
                            else "smaller_area_than_selected_candidate"
                        ),
                        "score": part_scores.get(key),
                        "area": int(np.count_nonzero(part_masks[key] > 0)),
                    }
                )
            object_selection = {
                "strategy": (
                    "largest_area_among_hand_adjacent_prompt_masks"
                    if reference_mask is not None
                    else "largest_area_among_prompt_masks"
                ),
                "selected_key": selected_key,
                "selected_prompt": str(selected["prompt"]),
                "selected_score": selected["score"],
                "selected_area": int(selected["area"]),
                "reference_gap_pixels": int(reference_gap_pixels)
                if reference_mask is not None
                else None,
                "candidate_count": len(prompts),
            }
        else:
            object_mask = np.zeros(image_shape, dtype=np.uint8)
            selected_key = None
            for key, _prompt in prompts:
                info = prompt_selection.get(key, {})
                skipped.append(
                    {
                        "key": key,
                        "reason": info.get("rejection_reason", "no_selected_mask"),
                        "score": part_scores.get(key),
                        "area": 0,
                    }
                )
            object_selection = {
                "strategy": (
                    "largest_area_among_hand_adjacent_prompt_masks"
                    if reference_mask is not None
                    else "largest_area_among_prompt_masks"
                ),
                "selected_key": None,
                "selected_prompt": None,
                "selected_score": None,
                "selected_area": 0,
                "reference_gap_pixels": int(reference_gap_pixels)
                if reference_mask is not None
                else None,
                "candidate_count": len(prompts),
                "rejected": True,
                "rejection_reason": (
                    "no_hand_adjacent_candidate"
                    if reference_mask is not None
                    else "no_object_candidate_mask"
                ),
            }

        merge_info = {
            "strategy": object_selection["strategy"],
            "merged": [selected_key] if selected_key is not None else [],
            "skipped": skipped,
            "scores": part_scores,
            "selected_key": object_selection["selected_key"],
            "selected_prompt": object_selection["selected_prompt"],
            "selected_score": object_selection["selected_score"],
            "selected_area": object_selection["selected_area"],
            "reference_gap_pixels": object_selection["reference_gap_pixels"],
            "candidate_count": len(prompts),
            "prompt_selection": prompt_selection,
        }
        return object_mask, part_masks, part_scores, merge_info, object_selection

    def segment_original_image(
        self,
        image_path: str,
        description: dict[str, str],
        *,
        object_prompt_mode: str,
        hand_prompt: str = "hand",
        include_fingers: bool = False,
        fingers_prompt: str = "fingers",
        max_merge_gap_pixels: int = 10,
        main_score_threshold: float = 0.5,
        auxiliary_score_threshold: float = 0.1,
    ) -> SegmentResult:
        image = Image.open(image_path).convert("RGB")
        self.set_image(image)
        image_shape = np.array(image).shape[:2]
        bbox_constraints = bbox_constraint_masks_from_description(description, image_shape)
        hand_bbox_mask = bbox_constraints.get("hand_mask") if bbox_constraints.get("available") else None
        object_bbox_mask = (
            bbox_constraints.get("object_mask") if bbox_constraints.get("available") else None
        )

        hand_prompts = build_hand_prompts(hand_prompt, include_fingers, fingers_prompt)
        hand, hand_part_masks, hand_part_scores, hand_merge_info = self.segment_prompts_union(
            hand_prompts,
            image_shape=image_shape,
            main_key="hand",
            max_merge_gap_pixels=max_merge_gap_pixels,
            main_score_threshold=main_score_threshold,
            auxiliary_score_threshold=auxiliary_score_threshold,
            target_bbox_mask=hand_bbox_mask,
            intersect_bbox_mask=object_bbox_mask,
            bbox_inside_threshold=BBOX_INSIDE_THRESHOLD,
        )
        hand_merge_info["bbox_constraints"] = bbox_constraints.get("pixel_bboxes", {})

        object_prompts = build_object_prompts(description, object_prompt_mode)
        use_bbox_object_filter = hand_bbox_mask is not None and object_bbox_mask is not None
        object_bbox_attempt = None
        if use_bbox_object_filter:
            object_mask, object_part_masks, object_part_scores, object_merge_info, object_selection = (
                self.segment_object_candidates_by_bbox_prompt_order(
                    object_prompts,
                    image_shape=image_shape,
                    main_score_threshold=main_score_threshold,
                    target_bbox_mask=object_bbox_mask,
                    intersect_bbox_mask=hand_bbox_mask,
                    bbox_inside_threshold=BBOX_INSIDE_THRESHOLD,
                )
            )
            object_bbox_attempt = {
                "merge_info": object_merge_info,
                "object_selection": object_selection,
            }
            if object_selection.get("rejected", False):
                print(
                    "[fallback] No bbox-constrained original object candidate; using legacy hand-adjacent area selection."
                )
                (
                    object_mask,
                    object_part_masks,
                    object_part_scores,
                    object_merge_info,
                    object_selection,
                ) = self.segment_object_candidates_by_area(
                    object_prompts,
                    image_shape=image_shape,
                    main_score_threshold=main_score_threshold,
                    reference_mask=hand,
                    reference_gap_pixels=max_merge_gap_pixels,
                )
                object_merge_info["bbox_filter_attempt"] = object_bbox_attempt
                object_selection["bbox_filter_fallback"] = True
        else:
            object_mask, object_part_masks, object_part_scores, object_merge_info, object_selection = (
                self.segment_object_candidates_by_area(
                    object_prompts,
                    image_shape=image_shape,
                    main_score_threshold=main_score_threshold,
                    reference_mask=hand,
                    reference_gap_pixels=max_merge_gap_pixels,
                )
            )
        object_merge_info["bbox_constraints"] = bbox_constraints.get("pixel_bboxes", {})

        hand_object, hand_object_merge_info = fill_inter_mask_gaps(
            hand,
            object_mask,
            max_gap_pixels=ORIGINAL_HAND_OBJECT_GAP_FILL_PIXELS,
        )
        return SegmentResult(
            masks={"hand": hand, "object": object_mask, "hand_object": hand_object},
            prompts={**dict(hand_prompts), **dict(object_prompts)},
            part_masks={**hand_part_masks, **object_part_masks},
            part_scores={**hand_part_scores, **object_part_scores},
            merge_info={
                "hand": hand_merge_info,
                "object": object_merge_info,
                "hand_object": hand_object_merge_info,
            },
            object_selection=object_selection,
        )

    def segment_inpaint_image(
        self,
        image_path: str,
        description: dict[str, str],
        *,
        object_prompt_mode: str,
        hand_reference_mask: np.ndarray | None = None,
        hand_reference_mask_path: str | None = None,
        max_merge_gap_pixels: int = 10,
        main_score_threshold: float = 0.5,
        auxiliary_score_threshold: float = 0.1,
        inpaint_bbox_min_area_ratio: float = 0.85,
        description_strategy: str = "recommended",
    ) -> SegmentResult:

        image = Image.open(image_path).convert("RGB")
        self.set_image(image)
        image_shape = (image.height, image.width)
        from ..vlm.recommendation import resolve_recommendation

        recommendation = resolve_recommendation(description, strategy=description_strategy)
        raw_bbox = normalized_bbox_to_pixel_bbox(
            parse_bbox_2d_value(description.get("object_bbox_2d")), image_shape
        )
        if raw_bbox is None:
            raise ValueError("A valid VLM object_bbox_2d is required for post-alignment selection")
        with self.autocast_context():
            self.processor.reset_all_prompts(self.inference_state)
            self.processor.set_confidence_threshold(0.0, self.inference_state)
            state = self.processor.set_text_prompt(
                state=self.inference_state, prompt=recommendation["text"]
            )
        masks, scores = state.get("masks"), state.get("scores")
        kept_masks, kept_scores, indices = [], [], []
        count = 0 if masks is None else len(masks)
        if masks is not None and scores is not None:
            scores_np = scores.detach().float().cpu().numpy().reshape(-1)
            if len(scores_np) != count:
                raise ValueError("SAM3 candidate mask/score counts differ")
            for idx in np.argsort(-scores_np, kind="stable"):
                score = float(scores_np[idx])
                if not np.isfinite(score) or score < main_score_threshold:
                    continue
                mask = masks[int(idx)].detach().cpu().numpy().squeeze() > 0
                if mask.shape != image_shape:
                    raise ValueError("SAM3 candidate mask must use the original image canvas")
                if not mask.any():
                    continue
                kept_masks.append(mask)
                kept_scores.append(score)
                indices.append(int(idx))
        packed = np.stack(kept_masks) if kept_masks else np.zeros((0, *image_shape), bool)

        preview = ensure_uint8_mask(packed[0]) if len(packed) else np.zeros(image_shape, np.uint8)
        selection = dict(
            rejected=not bool(len(packed)),
            selection_pending_alignment=True,
            description_policy="soft_only" if description_strategy == "soft" else "vlm_recommended_only",
            recommendation=recommendation,
            alternative_description_fallback=False,
            spatial_filter_applied=False,
            confidence_threshold=main_score_threshold,
            raw_vlm_bbox=list(raw_bbox),
            candidate_count=count,
            retained_candidate_count=len(packed),
            preview_only=True,
            final_selection_stage="align_inpaint",
        )
        return SegmentResult(
            masks={"object": preview},
            prompts={recommendation["key"]: recommendation["text"]},
            object_selection=selection,
            candidate_masks=packed,
            candidate_scores=np.asarray(kept_scores, np.float32),
            candidate_indices=np.asarray(indices, np.int64),
        )

    def segment_hoi_render(
        self,
        image_path: str,
        description: dict[str, str],
        *,
        object_prompt_mode: str,
        hand_prompt: str = "hand",
        include_fingers: bool = False,
        fingers_prompt: str = "fingers",
        foreground_mode: str = "auto",
        alpha_threshold: int = 1,
        background_threshold: int = 250,
        max_merge_gap_pixels: int = 10,
        main_score_threshold: float = 0.5,
        auxiliary_score_threshold: float = 0.1,
    ) -> SegmentResult:
        image = Image.open(image_path)
        rgb_image = image.convert("RGB")
        foreground = foreground_mask_from_image(
            image,
            mode=foreground_mode,
            alpha_threshold=alpha_threshold,
            background_threshold=background_threshold,
        )

        self.set_image(rgb_image)
        image_shape = np.array(rgb_image).shape[:2]
        hand_prompts = build_hand_prompts(hand_prompt, include_fingers, fingers_prompt)
        hand_part_masks, hand_part_scores, hand_selection_info = self.segment_prompt_parts(
            hand_prompts,
            image_shape=image_shape,
            main_key="hand",
            main_score_threshold=main_score_threshold,
            candidate_constraint_mask=foreground,
        )
        hand_part_masks = {
            key: ensure_uint8_mask((mask > 0) & (foreground > 0))
            for key, mask in hand_part_masks.items()
        }
        hand, hand_merge_info = merge_connected_prompt_masks(
            "hand",
            hand_part_masks,
            image_shape=image_shape,
            max_gap_pixels=max_merge_gap_pixels,
            part_scores=hand_part_scores,
            auxiliary_score_threshold=auxiliary_score_threshold,
        )
        hand_merge_info["prompt_selection"] = hand_selection_info

        object_prompts = build_object_prompts(description, object_prompt_mode)
        object_mask, object_part_masks, object_part_scores, object_merge_info, object_selection = (
            self.segment_object_candidates_by_area(
                object_prompts,
                image_shape=image_shape,
                main_score_threshold=main_score_threshold,
                reference_mask=hand,
                reference_gap_pixels=max_merge_gap_pixels,
                candidate_constraint_mask=foreground,
            )
        )
        object_part_masks = {
            key: ensure_uint8_mask((mask > 0) & (foreground > 0))
            for key, mask in object_part_masks.items()
        }
        object_mask = ensure_uint8_mask((object_mask > 0) & (foreground > 0))
        hand_object = union_masks([hand, object_mask], shape=image_shape)
        return SegmentResult(
            masks={"hand": hand, "object": object_mask, "hand_object": hand_object},
            prompts={**dict(hand_prompts), **dict(object_prompts)},
            part_masks={**hand_part_masks, **object_part_masks},
            part_scores={**hand_part_scores, **object_part_scores},
            merge_info={"hand": hand_merge_info, "object": object_merge_info},
            object_selection=object_selection,
        )


def save_segment_result(image_path: str, result: SegmentResult, output_dir: str) -> None:
    clear_output_dir(output_dir)
    image = Image.open(image_path).convert("RGB")
    for key, mask in result.masks.items():
        save_mask_and_rgba(
            image,
            mask,
            os.path.join(output_dir, f"{key}_mask.png"),
            os.path.join(output_dir, f"{key}_rgba.png"),
        )
    if result.candidate_masks is not None:
        np.savez_compressed(
            os.path.join(output_dir, "candidates.npz"),
            packed_masks=np.packbits(result.candidate_masks, axis=2),
            scores=result.candidate_scores,
            indices=result.candidate_indices,
            image_shape=np.array(result.candidate_masks.shape[1:], np.int64),
        )
    part_outputs = {}
    for key, mask in (result.part_masks or {}).items():
        score = (result.part_scores or {}).get(key)
        output_key = f"prompt_{key}"
        score_text = format_score_for_filename(score)
        save_mask_and_rgba(
            image,
            mask,
            os.path.join(output_dir, f"{output_key}_mask_{score_text}.png"),
            os.path.join(output_dir, f"{output_key}_rgba_{score_text}.png"),
        )
        part_outputs[key] = {
            "mask": os.path.join(output_dir, f"{output_key}_mask_{score_text}.png"),
            "rgba": os.path.join(output_dir, f"{output_key}_rgba_{score_text}.png"),
            "score": score,
        }
    summary_path = os.path.join(output_dir, "segment_summary.json")
    summary = {
        "image_path": image_path,
        "output_dir": output_dir,
        "prompts": result.prompts,
        "outputs": {
            key: {
                "mask": os.path.join(output_dir, f"{key}_mask.png"),
                "rgba": os.path.join(output_dir, f"{key}_rgba.png"),
            }
            for key in result.masks
        },
        "part_outputs": part_outputs,
        "part_scores": result.part_scores or {},
        "merge_info": result.merge_info or {},
        "object_selection": result.object_selection or {},
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")
