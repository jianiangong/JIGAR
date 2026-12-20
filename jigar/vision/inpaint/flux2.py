#!/usr/bin/env python3


from __future__ import annotations

import json
import os
from pathlib import Path

MODEL_CACHE_ROOT = Path(os.environ.get("JIGAR_MODEL_CACHE", "~/.cache/jigar")).expanduser()
os.environ.setdefault("HF_HOME", str(MODEL_CACHE_ROOT / "huggingface"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(MODEL_CACHE_ROOT / "huggingface" / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(MODEL_CACHE_ROOT / "huggingface" / "transformers"))
os.environ.setdefault("DIFFUSERS_CACHE", str(MODEL_CACHE_ROOT / "huggingface" / "diffusers"))
os.environ.setdefault("TORCH_HOME", str(MODEL_CACHE_ROOT / "torch"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("DIFFUSERS_OFFLINE", "1")

import numpy as np
import torch
from diffusers.utils import load_image
from PIL import Image, ImageFilter


NUM_INFERENCE_STEPS = 28
MODEL_ID = "diffusers/FLUX.2-dev-bnb-4bit"
NEGATIVE_PROMPT = "hands, fingers, arms, person, human, skin, limb"
ROI_PADDING_PIXELS = 3
PASTE_MASK_DILATION_PIXELS = 3
FLUX_SIZE_MULTIPLE = 16
FULL_IMAGE_MODE_PAD16 = "pad16"
FULL_IMAGE_MODE_LETTERBOX_1024 = "letterbox_1024"
FULL_IMAGE_MODE_ROI_AREA_CENTERED_SQUARE = "roi_area_centered_square"
BASE_PROMPT_LINES = (
    "Reveal the complete target {response_text} by removing the hand and any other foreground content actually occluding it, including necessary forearm or other object portions. Remove only occluding content needed to reveal the target; do not remove unrelated scene objects.",
    "Keep all currently visible parts of the object fixed in their original image positions, "
    "with the same orientation, apparent size, contours, proportions, and surface details.",
    "Fill the regions previously covered by these occluders by continuing the object's existing surfaces and contours. "
    "Restore the surrounding background where removed occluding content was not covering the target.",
)
OCCLUDED_PART_PROMPT_LINE = (
    "Continue the existing structure of the {occluded_part} through its occluded region."
)
PROMPT_SUFFIX_LINE = "Preserve the original camera viewpoint, perspective, framing, and background."


def load_flux2_pipeline(torch_dtype: torch.dtype, device: str, cpu_offload: bool = True):

    try:
        from diffusers import AutoModel, Flux2Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Missing Flux2Pipeline. Activate your JIGAR Conda environment and run python install.py."
        ) from exc

    try:
        from transformers import Mistral3ForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            "Mistral3ForConditionalGeneration is not available. "
            "Activate your JIGAR Conda environment and run python install.py."
        ) from exc

    text_encoder = Mistral3ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        subfolder="text_encoder",
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=True,
    )
    transformer = AutoModel.from_pretrained(
        MODEL_ID,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=True,
    )
    pipe = Flux2Pipeline.from_pretrained(
        MODEL_ID,
        text_encoder=text_encoder,
        transformer=transformer,
        torch_dtype=torch_dtype,
        local_files_only=True,
    )

    if cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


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
            key
            in {
                "description_1",
                "description_2",
                "description_3",
                "object",
                "soft_description",
                "occluded_part",
                "recommended_description_key",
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


def build_inpaint_prompt(
    response_text: str, occluded_part: str, occluders_description: str | None = None
) -> str:
    lines = [line.format(response_text=response_text) for line in BASE_PROMPT_LINES]
    if occluded_part.strip().lower() != "body":
        lines.append(
            OCCLUDED_PART_PROMPT_LINE.format(
                occluded_part=occluded_part.strip(),
                response_text=response_text,
            )
        )
    if occluders_description and occluders_description.strip().lower() not in (
        "none",
        "uncertain",
        "unknown",
    ):
        lines.append(
            "Possible foreground occluders suggested from the original image: "
            + occluders_description.strip()
            + ". Treat this as a hint, not a command to remove unrelated content."
        )
    lines.append(PROMPT_SUFFIX_LINE.format(response_text=response_text))
    lines.append(
        "Keep every currently visible pixel of the held object unchanged. Complete only its occluded parts in its original pose and orientation. Do not rotate, straighten, or reposition the object to show it more fully."
    )
    return "\n".join(lines)


def load_inpaint_prompt_terms(output_root: Path, image_name: str, *, description_strategy="recommended"):
    from ..vlm.recommendation import resolve_recommendation

    description_path = output_root / image_name / "VLM_description.json"
    with description_path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    description = normalize_vlm_description(data.get("description", data))
    recommendation = resolve_recommendation(description, strategy=description_strategy)
    return (
        recommendation,
        description.get("occluded_part") or "body",
        description.get("soft_description"),
    )


def load_binary_mask(mask_path: Path, image_size: tuple[int, int], label: str) -> np.ndarray:
    if not mask_path.exists():
        raise FileNotFoundError(f"Missing {label} mask: {mask_path}")

    mask_image = Image.open(mask_path).convert("L")
    if mask_image.size != image_size:
        resample_nearest = getattr(Image, "Resampling", Image).NEAREST
        print(f"[warn] Resizing {label} mask from {mask_image.size} to {image_size}: {mask_path}")
        mask_image = mask_image.resize(image_size, resample=resample_nearest)

    mask = np.array(mask_image, dtype=np.uint8) > 0
    if not np.any(mask):
        raise ValueError(f"Empty {label} mask: {mask_path}")
    return mask


def load_original_masks(
    output_root: Path, image_name: str, image_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    original_segment_dir = output_root / image_name / "hoi_segment" / "original"
    hand_mask = load_binary_mask(original_segment_dir / "hand_mask.png", image_size, "hand")
    object_mask = load_binary_mask(original_segment_dir / "object_mask.png", image_size, "object")
    return hand_mask, object_mask


def compute_roi_box(
    mask: np.ndarray, image_size: tuple[int, int], padding: int
) -> tuple[int, int, int, int]:
    if not np.any(mask):
        raise ValueError("Cannot compute ROI from an empty union mask")

    width, height = image_size
    ys, xs = np.nonzero(mask)
    x0 = max(0, int(xs.min()) - padding)
    y0 = max(0, int(ys.min()) - padding)
    x1 = min(width, int(xs.max()) + 1 + padding)
    y1 = min(height, int(ys.max()) + 1 + padding)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"Invalid ROI box computed from masks: {(x0, y0, x1, y1)}")
    return x0, y0, x1, y1


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool)
    mask_uint8 = mask.astype(np.uint8) * 255
    size = radius * 2 + 1
    dilated = Image.fromarray(mask_uint8).filter(ImageFilter.MaxFilter(size=size))
    return np.array(dilated, dtype=np.uint8) > 0


def ceil_to_multiple(value: int, multiple: int) -> int:
    return ((int(value) + multiple - 1) // multiple) * multiple


def pad_image_to_multiple(image: Image.Image, multiple: int) -> tuple[Image.Image, tuple[int, int]]:
    width, height = image.size
    padded_width = ceil_to_multiple(width, multiple)
    padded_height = ceil_to_multiple(height, multiple)
    if (padded_width, padded_height) == (width, height):
        return image, (0, 0)

    padded = Image.new(image.mode, (padded_width, padded_height))
    padded.paste(image, (0, 0))

    if padded_width > width:
        right_edge = image.crop((width - 1, 0, width, height))
        padded.paste(right_edge.resize((padded_width - width, height)), (width, 0))
    if padded_height > height:
        bottom_edge = padded.crop((0, height - 1, padded_width, height))
        padded.paste(bottom_edge.resize((padded_width, padded_height - height)), (0, height))

    return padded, (padded_width - width, padded_height - height)


def get_resize_resample():
    return getattr(Image, "Resampling", Image).BICUBIC


def edge_pad_to_size(
    image: Image.Image,
    target_size: tuple[int, int],
    offset: tuple[int, int],
) -> Image.Image:
    width, height = image.size
    target_width, target_height = target_size
    offset_x, offset_y = offset
    if width > target_width or height > target_height:
        raise ValueError(f"Image size {image.size} is larger than target pad size {target_size}")
    if (
        offset_x < 0
        or offset_y < 0
        or offset_x + width > target_width
        or offset_y + height > target_height
    ):
        raise ValueError(
            f"Invalid pad offset {offset} for image size {image.size} and target {target_size}"
        )

    padded = Image.new(image.mode, target_size)
    padded.paste(image, offset)

    if offset_x > 0:
        left_edge = image.crop((0, 0, 1, height)).resize((offset_x, height))
        padded.paste(left_edge, (0, offset_y))
    right_pad = target_width - offset_x - width
    if right_pad > 0:
        right_edge = image.crop((width - 1, 0, width, height)).resize((right_pad, height))
        padded.paste(right_edge, (offset_x + width, offset_y))

    if offset_y > 0:
        top_band = padded.crop((0, offset_y, target_width, offset_y + 1)).resize(
            (target_width, offset_y)
        )
        padded.paste(top_band, (0, 0))
    bottom_pad = target_height - offset_y - height
    if bottom_pad > 0:
        bottom_band = padded.crop((0, offset_y + height - 1, target_width, offset_y + height)).resize(
            (target_width, bottom_pad)
        )
        padded.paste(bottom_band, (0, offset_y + height))

    return padded


def letterbox_image_to_square(
    image: Image.Image,
    target_size: int,
) -> tuple[Image.Image, dict[str, object]]:
    width, height = image.size
    scale = min(1.0, target_size / max(width, height))
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))

    resized = image
    if (resized_width, resized_height) != image.size:
        resized = image.resize((resized_width, resized_height), resample=get_resize_resample())

    offset_x = (target_size - resized_width) // 2
    offset_y = (target_size - resized_height) // 2
    letterboxed = edge_pad_to_size(resized, (target_size, target_size), (offset_x, offset_y))
    meta = {
        "target_size_wh": [target_size, target_size],
        "scale": float(scale),
        "resized_size_wh": [resized_width, resized_height],
        "offset_xy": [offset_x, offset_y],
        "pad_left_top_right_bottom_px": [
            offset_x,
            offset_y,
            target_size - offset_x - resized_width,
            target_size - offset_y - resized_height,
        ],
    }
    return letterboxed, meta


def restore_letterboxed_image(
    image: Image.Image, original_size: tuple[int, int], meta: dict[str, object]
) -> Image.Image:
    resized_width, resized_height = [int(v) for v in meta["resized_size_wh"]]
    offset_x, offset_y = [int(v) for v in meta["offset_xy"]]
    content = image.crop((offset_x, offset_y, offset_x + resized_width, offset_y + resized_height))
    if content.size == original_size:
        return content
    return content.resize(original_size, resample=get_resize_resample())


def build_roi_area_centered_square_input(
    image: Image.Image,
    roi_box: tuple[int, int, int, int],
    target_size: int,
    target_area_fraction: float,
    foreground_mask: np.ndarray | None = None,
    background_blur: str = "none",
) -> tuple[Image.Image, dict[str, object]]:
    image_width, image_height = image.size
    x0, y0, x1, y1 = roi_box
    roi_width = x1 - x0
    roi_height = y1 - y0
    if roi_width <= 0 or roi_height <= 0:
        raise ValueError(f"Invalid ROI box for centered square input: {roi_box}")

    from .crop_geometry import square_crop

    roi_area = roi_width * roi_height
    (crop_x0, crop_y0, crop_x1, crop_y1), crop_policy = square_crop(
        image.size, roi_box, target_size, target_area_fraction
    )
    crop_side = crop_x1 - crop_x0

    inter_x0 = max(0, crop_x0)
    inter_y0 = max(0, crop_y0)
    inter_x1 = min(image_width, crop_x1)
    inter_y1 = min(image_height, crop_y1)
    if inter_x0 >= inter_x1 or inter_y0 >= inter_y1:
        raise ValueError(
            f"Centered square crop does not intersect the image: {(crop_x0, crop_y0, crop_x1, crop_y1)}"
        )

    content = image.crop((inter_x0, inter_y0, inter_x1, inter_y1))
    paste_offset = (inter_x0 - crop_x0, inter_y0 - crop_y0)
    source_square = edge_pad_to_size(content, (crop_side, crop_side), paste_offset)
    model_image = source_square.resize((target_size, target_size), resample=get_resize_resample())
    from .background_padding import crop_mask, fill_background

    crop_box = (crop_x0, crop_y0, crop_x1, crop_y1)
    valid = crop_mask(np.ones((image_height, image_width), bool), crop_box, model_image.size)
    if foreground_mask is None:
        foreground_mask = np.zeros((image_height, image_width), bool)
        foreground_mask[max(0, y0) : min(image_height, y1), max(0, x0) : min(image_width, x1)] = True
    if np.asarray(foreground_mask).shape != (image_height, image_width):
        raise ValueError("Foreground mask must match original image")
    foreground = crop_mask(foreground_mask, crop_box, model_image.size)
    model_image, padding_policy = fill_background(model_image, valid, foreground)
    crop_policy.update(padding_policy)
    if background_blur == "progressive_seam":
        from .progressive_blur import progressive_blur
        from .seam_blur import soften_seam

        model_image, blur_meta, _ = progressive_blur(model_image, foreground, sigma_max=8)
        model_image, _, seam_meta = soften_seam(model_image, valid)
        crop_policy["background_blur"] = dict(
            mode=background_blur, progressive=blur_meta, seam=seam_meta
        )
    elif background_blur != "none":
        raise ValueError(f"Unsupported background_blur: {background_blur}")
    else:
        crop_policy["background_blur"] = dict(mode="none")

    scale = target_size / crop_side
    roi_box_in_model = [
        (x0 - crop_x0) * scale,
        (y0 - crop_y0) * scale,
        (x1 - crop_x0) * scale,
        (y1 - crop_y0) * scale,
    ]
    roi_area_fraction = roi_area / float(crop_side * crop_side)
    roi_model_width = roi_box_in_model[2] - roi_box_in_model[0]
    roi_model_height = roi_box_in_model[3] - roi_box_in_model[1]

    meta = {
        **crop_policy,
        "target_size_wh": [target_size, target_size],
        "target_area_fraction": float(target_area_fraction),
        "source_crop_box_xyxy": [crop_x0, crop_y0, crop_x1, crop_y1],
        "source_crop_size_wh": [crop_side, crop_side],
        "source_intersection_box_xyxy": [inter_x0, inter_y0, inter_x1, inter_y1],
        "source_paste_offset_xy": [paste_offset[0], paste_offset[1]],
        "scale_to_model": float(scale),
        "roi_box_in_model_xyxy": [float(v) for v in roi_box_in_model],
        "roi_size_in_model_wh": [float(roi_model_width), float(roi_model_height)],
        "roi_area_fraction_in_source_crop": float(roi_area_fraction),
        "roi_area_fraction_in_model": float(
            (roi_model_width * roi_model_height) / (target_size * target_size)
        ),
    }
    return model_image, meta


def restore_roi_area_centered_square_to_full(
    generated_image: Image.Image,
    original_image: Image.Image,
    meta: dict[str, object],
) -> Image.Image:
    crop_side, _ = [int(v) for v in meta["source_crop_size_wh"]]
    inter_x0, inter_y0, inter_x1, inter_y1 = [int(v) for v in meta["source_intersection_box_xyxy"]]
    offset_x, offset_y = [int(v) for v in meta["source_paste_offset_xy"]]

    generated_square = generated_image.resize((crop_side, crop_side), resample=get_resize_resample())
    generated_intersection = generated_square.crop(
        (offset_x, offset_y, offset_x + (inter_x1 - inter_x0), offset_y + (inter_y1 - inter_y0))
    )

    raw_full = original_image.copy()
    raw_full.paste(generated_intersection, (inter_x0, inter_y0))
    return raw_full


def crop_to_original_size(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    width, height = size
    if image.size == size:
        return image
    if image.size[0] < width or image.size[1] < height:
        raise ValueError(f"FLUX ROI output {image.size} is smaller than original ROI size {size}")
    return image.crop((0, 0, width, height))


def resize_to_match(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    if image.size == size:
        return image
    print(f"[warn] Resizing FLUX ROI output from {image.size} to {size}.")
    return image.resize(size, resample=get_resize_resample())


def paste_roi_hand_pixels(
    original_image: Image.Image,
    generated_roi: Image.Image,
    roi_box: tuple[int, int, int, int],
    paste_mask_roi: np.ndarray,
) -> Image.Image:
    x0, y0, x1, y1 = roi_box
    generated_roi = resize_to_match(generated_roi.convert("RGB"), (x1 - x0, y1 - y0))
    original_np = np.array(original_image.convert("RGB"), dtype=np.uint8)
    generated_np = np.array(generated_roi, dtype=np.uint8)

    if paste_mask_roi.shape != generated_np.shape[:2]:
        raise ValueError(
            f"Paste mask shape {paste_mask_roi.shape} does not match generated ROI shape {generated_np.shape[:2]}"
        )

    original_roi_np = original_np[y0:y1, x0:x1]
    original_roi_np[paste_mask_roi] = generated_np[paste_mask_roi]
    return Image.fromarray(original_np)


def paste_full_hand_pixels(
    original_image: Image.Image,
    generated_image: Image.Image,
    paste_mask: np.ndarray,
) -> Image.Image:
    generated_image = crop_to_original_size(generated_image.convert("RGB"), original_image.size)
    original_np = np.array(original_image.convert("RGB"), dtype=np.uint8)
    generated_np = np.array(generated_image, dtype=np.uint8)

    if paste_mask.shape != generated_np.shape[:2]:
        raise ValueError(
            f"Paste mask shape {paste_mask.shape} does not match generated image shape {generated_np.shape[:2]}"
        )

    original_np[paste_mask] = generated_np[paste_mask]
    return Image.fromarray(original_np)


def save_binary_mask(mask: np.ndarray, path: Path) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def save_roi_meta(
    path: Path,
    *,
    image_path: Path,
    prompt: str,
    selected_description: str,
    occluded_part: str,
    roi_box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    roi_size: tuple[int, int],
    padded_roi_size: tuple[int, int] | None = None,
    roi_pad_right_bottom: tuple[int, int] | None = None,
    crop_roi: bool = True,
    model_input_size: tuple[int, int] | None = None,
    model_input_pad_right_bottom: tuple[int, int] | None = None,
    paste_mask_pixels: int,
    guidance_scale: float,
    prompt_response_text: str | None = None,
    vlm_soft_description: str | None = None,
    soft_object_prompt: bool = False,
    soft_prompt_source: str = "disabled",
    recommendation: dict | None = None,
    input_roi_path: Path | None = None,
    raw_roi_path: Path | None = None,
    raw_full_path: Path | None = None,
    legal_edit_mask_path: Path | None = None,
    full_image_mode: str = FULL_IMAGE_MODE_PAD16,
    full_model_size: int | None = None,
    full_letterbox_meta: dict[str, object] | None = None,
    full_roi_area_centered_square_meta: dict[str, object] | None = None,
) -> None:
    payload = {
        "image_path": str(image_path),
        "prompt": prompt,
        "selected_description": selected_description,
        "recommendation": recommendation,
        "description_policy": "vlm_recommended",
        "occluded_part": occluded_part,
        "roi_box_xyxy": list(roi_box),
        "image_size_wh": list(image_size),
        "roi_size_wh": list(roi_size),
        "padded_roi_size_wh": list(padded_roi_size or roi_size),
        "roi_pad_right_bottom_px": list(roi_pad_right_bottom or (0, 0)),
        "crop_roi": bool(crop_roi),
        "model_input_size_wh": list(model_input_size or padded_roi_size or roi_size),
        "model_input_pad_right_bottom_px": list(
            model_input_pad_right_bottom or roi_pad_right_bottom or (0, 0)
        ),
        "flux_size_multiple": FLUX_SIZE_MULTIPLE,
        "roi_padding_pixels": ROI_PADDING_PIXELS,
        "paste_mask_dilation_pixels": PASTE_MASK_DILATION_PIXELS,
        "paste_mask_pixels": int(paste_mask_pixels),
        "guidance_scale": float(guidance_scale),
        "prompt_response_text": prompt_response_text or selected_description,
        "vlm_soft_description": vlm_soft_description,
        "soft_object_prompt": bool(soft_object_prompt),
        "soft_prompt_source": soft_prompt_source,
        "full_image_mode": full_image_mode,
        "full_model_size": full_model_size,
        "full_letterbox_meta": full_letterbox_meta,
        "full_roi_area_centered_square_meta": full_roi_area_centered_square_meta,
        "input_roi_path": str(input_roi_path) if input_roi_path is not None else None,
        "raw_roi_path": str(raw_roi_path) if raw_roi_path is not None else None,
        "raw_full_path": str(raw_full_path) if raw_full_path is not None else None,
        "legal_edit_mask_path": str(legal_edit_mask_path) if legal_edit_mask_path is not None else None,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def process_image(
    *,
    pipe,
    image_path: Path,
    output_root: Path,
    seed: int,
    output_subdir: str,
    guidance_scale: float,
    device: str,
    crop_roi: bool,
    full_image_mode: str,
    full_model_size: int,
    roi_target_area_fraction: float,
    soft_object_prompt: bool | None = None,
    soft_prompt_map: dict[str, dict[str, str]] | None = None,
    description_strategy: str = "recommended",
    background_blur: str = "progressive_seam",
) -> Path:
    image_name = image_path.stem

    recommendation, occluded_part, vlm_soft_description = load_inpaint_prompt_terms(
        output_root, image_name, description_strategy=description_strategy
    )
    response_text = recommendation["text"]

    save_dir = output_root / image_name / output_subdir
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{image_name}_inpainted_object.png"
    input_roi_path = save_dir / f"{image_name}_input_roi.png"
    raw_roi_path = save_dir / f"{image_name}_flux_raw_roi.png"
    raw_full_path = save_dir / f"{image_name}_flux_raw_full.png"
    legal_edit_mask_path = save_dir / "legal_edit_mask.png"
    meta_path = save_dir / "inpaint_roi_meta.json"

    input_image = load_image(str(image_path)).convert("RGB")
    image_size = input_image.size
    hand_mask, object_mask = load_original_masks(output_root, image_name, image_size)
    union_mask = hand_mask | object_mask
    roi_box = compute_roi_box(union_mask, image_size, ROI_PADDING_PIXELS)
    x0, y0, x1, y1 = roi_box
    roi_image = input_image.crop(roi_box)
    roi_image.save(input_roi_path)
    padded_roi_image, roi_pad_right_bottom = pad_image_to_multiple(roi_image, FLUX_SIZE_MULTIPLE)
    hand_mask_roi = hand_mask[y0:y1, x0:x1]
    paste_mask_roi = dilate_mask(hand_mask_roi, PASTE_MASK_DILATION_PIXELS)
    paste_mask_full = dilate_mask(hand_mask, PASTE_MASK_DILATION_PIXELS)
    if not np.any(paste_mask_roi):
        raise ValueError(f"Empty paste mask after dilation for {image_name}")

    full_letterbox_meta = None
    full_roi_area_centered_square_meta = None
    if crop_roi:
        model_input_image = padded_roi_image
        model_input_pad_right_bottom = roi_pad_right_bottom
    elif full_image_mode == FULL_IMAGE_MODE_LETTERBOX_1024:
        model_input_image, full_letterbox_meta = letterbox_image_to_square(input_image, full_model_size)
        model_input_pad_right_bottom = (0, 0)
    elif full_image_mode == FULL_IMAGE_MODE_ROI_AREA_CENTERED_SQUARE:
        model_input_image, full_roi_area_centered_square_meta = build_roi_area_centered_square_input(
            input_image,
            roi_box,
            full_model_size,
            roi_target_area_fraction,
            foreground_mask=union_mask,
            background_blur=background_blur,
        )
        model_input_pad_right_bottom = (0, 0)
    else:
        model_input_image, model_input_pad_right_bottom = pad_image_to_multiple(
            input_image, FLUX_SIZE_MULTIPLE
        )

    prompt_response_text = recommendation["text"]
    soft_prompt_source = recommendation["source"]
    with (output_root / image_name / "VLM_description.json").open() as stream:
        prompt_data = json.load(stream)
    occluders = normalize_vlm_description(prompt_data.get("description", prompt_data)).get(
        "occluders_description"
    )
    prompt = build_inpaint_prompt(prompt_response_text, occluded_part, occluders)

    model_input_image.save(save_dir / "model_input.png")
    if full_roi_area_centered_square_meta is not None:
        from .background_padding import crop_mask

        valid_input = crop_mask(
            np.ones((input_image.height, input_image.width), bool),
            tuple(full_roi_area_centered_square_meta["source_crop_box_xyxy"]),
            model_input_image.size,
        )
        save_binary_mask(valid_input, save_dir / "model_valid_mask.png")

    generated_padded = pipe(
        image=model_input_image,
        prompt=prompt,
        guidance_scale=guidance_scale,
        num_inference_steps=NUM_INFERENCE_STEPS,
        generator=torch.Generator(device=device).manual_seed(seed),
        height=model_input_image.size[1],
        width=model_input_image.size[0],
    ).images[0]

    generated_padded.convert("RGB").save(save_dir / "model_output.png")

    if crop_roi:
        generated_roi = crop_to_original_size(generated_padded.convert("RGB"), roi_image.size)
        generated_roi.save(raw_roi_path)
        raw_full = input_image.copy()
        raw_full.paste(generated_roi, roi_box)
        result = paste_roi_hand_pixels(input_image, generated_roi, roi_box, paste_mask_roi)
        legal_edit_mask = np.zeros_like(hand_mask, dtype=bool)
        legal_edit_mask[y0:y1, x0:x1] = paste_mask_roi
    else:
        if full_image_mode == FULL_IMAGE_MODE_LETTERBOX_1024:
            if full_letterbox_meta is None:
                raise RuntimeError("Missing full-image letterbox metadata")
            raw_full = restore_letterboxed_image(
                generated_padded.convert("RGB"), input_image.size, full_letterbox_meta
            )
        elif full_image_mode == FULL_IMAGE_MODE_ROI_AREA_CENTERED_SQUARE:
            if full_roi_area_centered_square_meta is None:
                raise RuntimeError("Missing full-image ROI-centered square metadata")
            raw_full = restore_roi_area_centered_square_to_full(
                generated_padded.convert("RGB"),
                input_image,
                full_roi_area_centered_square_meta,
            )
        else:
            raw_full = crop_to_original_size(generated_padded.convert("RGB"), input_image.size)
        generated_roi = raw_full.crop(roi_box)
        generated_roi.save(raw_roi_path)
        result = paste_full_hand_pixels(input_image, raw_full, paste_mask_full)
        legal_edit_mask = paste_mask_full

    raw_full.save(raw_full_path)
    result.save(save_path)
    save_binary_mask(legal_edit_mask, legal_edit_mask_path)
    save_roi_meta(
        meta_path,
        image_path=image_path,
        prompt=prompt,
        selected_description=response_text,
        occluded_part=occluded_part,
        roi_box=roi_box,
        image_size=image_size,
        roi_size=roi_image.size,
        padded_roi_size=padded_roi_image.size,
        roi_pad_right_bottom=roi_pad_right_bottom,
        crop_roi=crop_roi,
        model_input_size=model_input_image.size,
        model_input_pad_right_bottom=model_input_pad_right_bottom,
        paste_mask_pixels=int(np.count_nonzero(paste_mask_full if not crop_roi else paste_mask_roi)),
        guidance_scale=guidance_scale,
        prompt_response_text=prompt_response_text,
        vlm_soft_description=vlm_soft_description,
        soft_object_prompt=recommendation["key"] == "soft_description",
        recommendation=recommendation,
        soft_prompt_source=soft_prompt_source,
        input_roi_path=input_roi_path,
        raw_roi_path=raw_roi_path,
        raw_full_path=raw_full_path,
        legal_edit_mask_path=legal_edit_mask_path,
        full_image_mode=full_image_mode if not crop_roi else FULL_IMAGE_MODE_PAD16,
        full_model_size=full_model_size if not crop_roi else None,
        full_letterbox_meta=full_letterbox_meta,
        full_roi_area_centered_square_meta=full_roi_area_centered_square_meta,
    )
    print(f"[done] {image_name} roi={roi_box} -> {save_path}")
    return raw_full_path
