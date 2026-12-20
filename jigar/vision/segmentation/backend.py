from __future__ import annotations
import os
from pathlib import Path
from ...pipeline.validation import validate_mask


def load_model(cfg, items):
    if home := cfg.get("sam3_home"):
        hub = str(Path(home) / "hub")
        os.environ.update(HF_HOME=home, HF_HUB_CACHE=hub, HUGGINGFACE_HUB_CACHE=hub)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from .sam3 import SAM3Segmenter

    return SAM3Segmenter()


def run_case(model, case, cfg, *, stage):
    from PIL import Image
    from .sam3 import load_vlm_description, save_segment_result

    root = Path(case["root"])
    desc = load_vlm_description(str(root / "VLM_description.json"))
    options = dict(cfg["segment"])
    if stage == "segment_original":
        options.pop("inpaint_bbox_min_area_ratio", None)
        image = Path(case["image"])
        out = root / "hoi_segment/original"
        result = model.segment_original_image(
            str(image), desc, hand_prompt="hand", include_fingers=False, **options
        )
    else:
        image = root / f"inpaint/{case['id']}_flux_raw_full.png"
        out = root / "hoi_segment/obj_inpaint_segment"
        from ...pipeline.io import read_json, sha
        from .completed import options as completion_options, segment

        policy = completion_options(cfg)["policy"]
        meta = root / "inpaint/inpaint_roi_meta.json"
        if policy == "two_round":
            validation = root / "inpaint/validation.json"
            source = read_json(validation) if validation.exists() else {}
            if source.get("raw_full_sha256") and source["raw_full_sha256"] != sha(image):
                raise ValueError("FLUX image changed after inpaint; rerun inpaint")
            previous = []
            if cfg.get("_completed_segmentation_round") == 2:
                import numpy as np

                with np.load(root / "first_candidates.npz", allow_pickle=False) as z:
                    if tuple(z["image_shape"]) != (Image.open(image).height, Image.open(image).width):
                        raise ValueError("Previous candidate canvas mismatch")
                    previous = list(
                        np.unpackbits(z["packed_masks"], axis=2, count=int(z["image_shape"][1])).astype(
                            bool
                        )
                    )
            result = segment(model, str(image), desc, cfg, previous_masks=previous)
        else:
            from ..vlm.recommendation import resolve_recommendation

            strategy = cfg["inpaint"].get("description_strategy", "recommended")
            recommendation = resolve_recommendation(desc, strategy=strategy)
            if meta.is_file():
                previous = read_json(meta).get("recommendation")
                if previous and (previous.get("key"), previous.get("text")) != (
                    recommendation["key"],
                    recommendation["text"],
                ):
                    raise ValueError(
                        "Recommended description changed since inpaint; rerun inpaint before segment_inpaint"
                    )
            result = model.segment_inpaint_image(
                str(image),
                desc,
                description_strategy=strategy,
                hand_reference_mask_path=str(root / "hoi_segment/original/hand_mask.png"),
                **options,
            )
    if stage == "segment_inpaint":
        from ...pipeline.io import sha

        result.object_selection["vlm_sha256"] = sha(root / "VLM_description.json")
        result.object_selection["inpaint_sha256"] = sha(image)
    save_segment_result(str(image), result, str(out))
    if stage == "segment_inpaint" and result.object_selection.get("rejected", False):
        raise ValueError(
            "No usable object candidate for completion descriptions; see "
            + str(out / "segment_summary.json")
        )
    size = Image.open(image).size
    validate_mask(out / "object_mask.png", size)
    if stage == "segment_original":
        validate_mask(out / "hand_mask.png", size)
