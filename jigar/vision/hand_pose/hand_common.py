from __future__ import annotations
import json, math, re, shutil
from pathlib import Path
import numpy as np

SELECTED_HAND_OBJ_NAME = "selected_hand.obj"

DEFAULT_SELECTION_METADATA = "selected_hand.json"


def require_pillow():
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "This script needs Pillow for PNG/JPEG loading. Run it in the selected hand-estimator "
            "environment or install Pillow there."
        ) from exc
    return Image


BBOX_EXPANSION_FRACTION = 0.15

CANDIDATE_INSIDE_THRESHOLD = 0.5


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


def normalized_bbox_to_pixel_bbox(
    bbox_2d: list[int] | None, image_size: tuple[int, int]
) -> tuple[float, float, float, float] | None:
    if bbox_2d is None:
        return None
    width, height = image_size
    if width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = bbox_2d
    px1 = max(0.0, min(float(width - 1), x1 / 1000.0 * width))
    py1 = max(0.0, min(float(height - 1), y1 / 1000.0 * height))
    px2 = max(0.0, min(float(width), x2 / 1000.0 * width))
    py2 = max(0.0, min(float(height), y2 / 1000.0 * height))
    if px2 <= px1 or py2 <= py1:
        return None
    return px1, py1, px2, py2


def expand_pixel_bbox(
    bbox: tuple[float, float, float, float] | None,
    image_size: tuple[int, int],
    fraction: float = BBOX_EXPANSION_FRACTION,
) -> tuple[float, float, float, float] | None:
    if bbox is None:
        return None
    width, height = image_size
    x1, y1, x2, y2 = bbox
    pad_x = (x2 - x1) * float(fraction)
    pad_y = (y2 - y1) * float(fraction)
    x1 = max(0.0, x1 - pad_x)
    y1 = max(0.0, y1 - pad_y)
    x2 = min(float(width), x2 + pad_x)
    y2 = min(float(height), y2 + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def bbox_area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def bbox_intersection_area(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1)


def candidate_inside_bbox_ratio(
    candidate_bbox: tuple[float, float, float, float],
    target_bbox: tuple[float, float, float, float],
) -> float:
    area = bbox_area(candidate_bbox)
    if area <= 0.0:
        return 0.0
    return bbox_intersection_area(candidate_bbox, target_bbox) / area


def load_vlm_hand_bbox(results_root: Path, image_name: str) -> list[int] | None:
    description_path = results_root / image_name / "VLM_description.json"
    if not description_path.is_file():
        return None
    try:
        data = json.loads(description_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[warn] Failed to read VLM bbox for {image_name}: {exc}")
        return None
    description = data.get("description", {})
    if not isinstance(description, dict):
        return None
    return parse_bbox_2d_value(description.get("hand_bbox_2d"))


def selected_debug_hand_entries(
    debug_info: dict[str, object], hand_box_count: int
) -> list[dict[str, object]]:
    hands = [item for item in debug_info.get("hands", []) if isinstance(item, dict)]
    selected = [item for item in hands if item.get("kept") and item.get("selected_as_best")]
    if len(selected) == hand_box_count:
        return selected
    kept = [item for item in hands if item.get("kept")]
    if len(kept) == hand_box_count:
        return kept
    if len(selected) < hand_box_count <= len(kept):
        return kept[:hand_box_count]
    return [{} for _ in range(hand_box_count)]


def hand_confidence_tuple(entry: dict[str, object]) -> tuple[float, float, float]:
    return (
        float(entry.get("valid_keypoints", 0.0) or 0.0),
        float(entry.get("max_conf", 0.0) or 0.0),
        float(entry.get("mean_conf", 0.0) or 0.0),
    )


def legacy_select_hand_obj(output_dir: Path, image_name: str) -> Path:
    preferred = output_dir / f"{image_name}_0.obj"
    if preferred.is_file():
        return preferred
    return find_hand_objs(output_dir, image_name)[0]


def find_hand_objs(output_dir: Path, image_name: str) -> list[Path]:
    preferred = sorted(output_dir.glob(f"{image_name}_*.obj"))
    if preferred:
        return preferred
    fallback = sorted(
        path
        for path in output_dir.glob("*.obj")
        if path.name not in {"hand_textured.obj"} and not path.name.endswith("_textured.obj")
    )
    if not fallback:
        raise FileNotFoundError(f"No hand OBJ found in {output_dir}")
    return fallback


def select_hand_obj(
    output_dir: Path,
    image_name: str,
    *,
    image_path: Path | None = None,
    results_root: Path | None = None,
    metadata_filename: str = DEFAULT_SELECTION_METADATA,
) -> Path:
    metadata_path = output_dir / metadata_filename
    if image_path is None or results_root is None:
        return legacy_select_hand_obj(output_dir, image_name)

    hand_bbox_norm = load_vlm_hand_bbox(results_root, image_name)
    debug_path = output_dir / f"{image_name}_detection_debug.json"
    if hand_bbox_norm is None or not debug_path.is_file():
        selected = legacy_select_hand_obj(output_dir, image_name)
        metadata_path.write_text(
            json.dumps(
                {
                    "strategy": "legacy_first_obj_fallback",
                    "reason": "missing_vlm_hand_bbox_or_detection_debug",
                    "selected_obj": str(selected),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return selected

    Image = require_pillow()
    with Image.open(image_path) as image:
        image_size = image.size
    hand_bbox_pixel = normalized_bbox_to_pixel_bbox(hand_bbox_norm, image_size)
    expanded_hand_bbox = expand_pixel_bbox(hand_bbox_pixel, image_size)
    if expanded_hand_bbox is None:
        selected = legacy_select_hand_obj(output_dir, image_name)
        metadata_path.write_text(
            json.dumps(
                {
                    "strategy": "legacy_first_obj_fallback",
                    "reason": "invalid_expanded_hand_bbox",
                    "selected_obj": str(selected),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return selected

    try:
        debug_info = json.loads(debug_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[warn] Failed to read hand detection debug for {image_name}: {exc}")
        return legacy_select_hand_obj(output_dir, image_name)

    hand_boxes = debug_info.get("hand_boxes", [])
    if not isinstance(hand_boxes, list) or not hand_boxes:
        selected = legacy_select_hand_obj(output_dir, image_name)
        metadata_path.write_text(
            json.dumps(
                {
                    "strategy": "legacy_first_obj_fallback",
                    "reason": "missing_hand_boxes",
                    "selected_obj": str(selected),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return selected

    entries = selected_debug_hand_entries(debug_info, len(hand_boxes))
    candidates = []
    rejected = []
    for index, box_values in enumerate(hand_boxes):
        if not isinstance(box_values, (list, tuple)) or len(box_values) < 4:
            continue
        candidate_bbox = tuple(float(v) for v in box_values[:4])
        ratio = candidate_inside_bbox_ratio(candidate_bbox, expanded_hand_bbox)
        obj_path = output_dir / f"{image_name}_{index}.obj"
        confidence = hand_confidence_tuple(entries[index] if index < len(entries) else {})
        record = {
            "index": index,
            "obj": str(obj_path),
            "bbox_xyxy": list(candidate_bbox),
            "inside_expanded_hand_bbox_ratio": ratio,
            "confidence_tuple": list(confidence),
            "exists": obj_path.is_file(),
        }
        if obj_path.is_file() and ratio >= CANDIDATE_INSIDE_THRESHOLD:
            candidates.append((confidence, index, obj_path, record))
        else:
            rejected.append(record)

    if candidates:
        _confidence, index, selected, record = max(candidates, key=lambda item: (item[0], -item[1]))
        metadata = {
            "strategy": "highest_confidence_candidate_inside_expanded_hand_bbox",
            "inside_threshold": CANDIDATE_INSIDE_THRESHOLD,
            "hand_bbox_2d": hand_bbox_norm,
            "expanded_hand_bbox_xyxy": list(expanded_hand_bbox),
            "selected_index": index,
            "selected_obj": str(selected),
            "selected_candidate": record,
            "accepted_candidates": [item[3] for item in candidates],
            "rejected_candidates": rejected,
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[hand-select] {image_name}: selected {selected.name} ratio={record['inside_expanded_hand_bbox_ratio']:.3f}"
        )
        return selected

    selected = legacy_select_hand_obj(output_dir, image_name)
    metadata = {
        "strategy": "legacy_first_obj_fallback",
        "reason": "no_candidate_inside_expanded_hand_bbox",
        "inside_threshold": CANDIDATE_INSIDE_THRESHOLD,
        "hand_bbox_2d": hand_bbox_norm,
        "expanded_hand_bbox_xyxy": list(expanded_hand_bbox),
        "selected_obj": str(selected),
        "rejected_candidates": rejected,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[hand-select] {image_name}: no bbox-qualified candidate, fallback to {selected.name}")
    return selected


def write_selected_hand_copy(
    source_obj: Path,
    output_dir: Path,
    *,
    metadata_filename: str = DEFAULT_SELECTION_METADATA,
    backend: str | None = None,
) -> Path:
    selected_obj = output_dir / SELECTED_HAND_OBJ_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    if source_obj.resolve() != selected_obj.resolve():
        shutil.copy2(source_obj, selected_obj)

    metadata_path = output_dir / metadata_filename
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            metadata = {}
    else:
        metadata = {}
    metadata["selected_hand_obj"] = str(selected_obj)
    if backend is not None:
        metadata["backend"] = backend
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return selected_obj
