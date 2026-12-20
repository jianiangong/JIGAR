from pathlib import Path

STAGES = (
    "vlm",
    "segment_original",
    "inpaint",
    "segment_inpaint",
    "align_inpaint",
    "completion_review",
    "wilor",
    "hoi_preprocess",
    "hoi_reconstruct",
    "hoi_split",
    "hoi_fit",
    "hoi_reshape",
    "hoi_finalize",
)

DEFAULT_STAGES = STAGES
ENVIRONMENTS = dict(
    vlm="vlm",
    segment_original="segment",
    inpaint="inpaint",
    segment_inpaint="segment",
    align_inpaint="align",
    completion_review="vlm",
    wilor="wilor",
    hoi_preprocess="hoi",
    hoi_reconstruct="hoi",
    hoi_split="hoi_split",
    hoi_fit="hoi_fit",
    hoi_reshape="hoi",
    hoi_finalize="finalize",
)


def resolved_stages(stages):
    stages = list(stages)
    if (
        "align_inpaint" in stages
        and "completion_review" not in stages
        and any(s in stages for s in ("inpaint", "hoi_reshape"))
    ):
        stages.insert(stages.index("align_inpaint") + 1, "completion_review")
    if "hoi_fit" in stages and "hoi_reshape" in stages and "hoi_finalize" not in stages:
        stages.append("hoi_finalize")
    return stages


def outputs(stage, case_id, cfg=None, case=None):
    if stage == "hoi_reshape" and case is not None:
        from ..vision.completion_review.shape_gate import use_split

        if use_split(case, cfg):
            return ["hoi_reshape/metadata.json"]
    return {
        "vlm": ["VLM_description.json", "VLM_bbox_overlay.png"],
        "segment_original": [
            "hoi_segment/original/hand_mask.png",
            "hoi_segment/original/object_mask.png",
            "hoi_segment/original/hand_object_mask.png",
            "hoi_segment/original/hand_rgba.png",
            "hoi_segment/original/object_rgba.png",
            "hoi_segment/original/segment_summary.json",
        ],
        "inpaint": [
            f"inpaint/{case_id}_flux_raw_full.png",
            f"inpaint/{case_id}_inpainted_object.png",
            "inpaint/inpaint_roi_meta.json",
            "inpaint/legal_edit_mask.png",
            "inpaint/validation.json",
            "inpaint/model_input.png",
            "inpaint/model_output.png",
        ],
        "segment_inpaint": [
            "hoi_segment/obj_inpaint_segment/object_mask.png",
            "hoi_segment/obj_inpaint_segment/object_rgba.png",
            "hoi_segment/obj_inpaint_segment/segment_summary.json",
            "hoi_segment/obj_inpaint_segment/candidates.npz",
        ],
        "align_inpaint": [
            "alignment/" + p
            for p in (
                "object_mask.png",
                "object_rgba.png",
                "object_crop_rgba.png",
                "object_crop_white.png",
                "object_white.png",
                "overlay.png",
                "alignment.json",
            )
        ],
        "completion_review": ["completion/review.json", "completion/selection.json"],
        "wilor": [
            "wilor/selected_hand.obj",
            "wilor/selected_hand.json",
            f"wilor/{case_id}.pt",
            f"wilor/{case_id}_cam.json",
            "wilor/metadata.json",
            "wilor/hand.ply",
            "wilor/hand.glb",
            "wilor/parameters.json",
            f"wilor/hand_mask/{case_id}.png",
        ],
        "hoi_preprocess": ["hoi_prep/image_s.png", "hoi_prep/alpha_s.png", "hoi_prep/meta.json"]
        + (
            ["hoi_prep/alpha_s.npy"]
            if (cfg or {}).get("hoi_preprocess", {}).get("recipe", "none") == "up_v7aa"
            else []
        ),
        "hoi_reconstruct": [
            "hoi_reconstruct/union.ply",
            "hoi_reconstruct/union.npz",
            "hoi_reconstruct/frame.npz",
            "hoi_reconstruct/model_input_518.png",
            "hoi_reconstruct/render_front_518.png",
            "hoi_reconstruct/render_far_518.png",
            "hoi_reconstruct/model_inputs.npz",
            "hoi_reconstruct/model_inputs.json",
            "hoi_reconstruct/metadata.json",
        ],
        "hoi_split": [
            "hoi_split/hand.ply",
            "hoi_split/object.ply",
            "hoi_split/surface.ply",
            "hoi_split/field.npz",
            "hoi_split/surface_partition.npz",
            "hoi_split/metadata.json",
        ]
        + (
            ["hoi_split/hand_closed.ply", "hoi_split/object_closed.ply", "hoi_split/partition.npz"]
            if (cfg or {}).get("hoi_split", {}).get("closed", False)
            else []
        ),
        "hoi_fit": [
            "hoi_fit/" + p
            for p in ("hand.ply", "hand_standard.ply", "hand_stage2.ply", "fit.npz", "metadata.json")
        ],
        "hoi_finalize": [
            "final/" + p
            for p in (
                "hand.ply",
                "hand_standard.ply",
                "hand_stage2.ply",
                "hand_fit.npz",
                "object.ply",
                "object.npz",
                "frame.npz",
                "metadata.json",
            )
        ]
        + (
            ["final/transforms.npz"]
            if (cfg or {}).get("hoi_finalize", {}).get("output_frame") == "wilor"
            else []
        ),
        "hoi_reshape": [
            "hoi_reshape/object.ply",
            "hoi_reshape/object.npz",
            "hoi_reshape/input_cloud.ply",
            "hoi_reshape/model_input_518.png",
            "hoi_reshape/metadata.json",
        ],
    }[stage]


def inputs(stage, case, cfg=None, *, planned_stages=()):
    from .sources import original_masks, prep_alpha, object_source, case_path

    cfg = cfg or {}
    root = Path(case["root"])
    image = Path(case["image"])
    cid = case["id"]
    vlm = root / "VLM_description.json"
    seg = root / "hoi_segment/original"
    hand = seg / "hand_mask.png"
    obj = seg / "object_mask.png"
    if stage == "vlm":
        return [image] + ([vlm] if case.get("provided", {}).get("vlm") else [])
    if stage == "segment_original":
        return [image, vlm]
    if stage == "inpaint":
        return [image, vlm, hand, obj]
    if stage == "segment_inpaint":
        meta = root / "inpaint/inpaint_roi_meta.json"
        return (
            [root / f"inpaint/{cid}_flux_raw_full.png", vlm, hand]
            + ([meta] if meta.exists() else [])
            + ([root / "inpaint/validation.json"] if (root / "inpaint/validation.json").exists() else [])
            + ([root / "first_candidates.npz"] if cfg.get("_completed_segmentation_round") == 2 else [])
        )
    if stage == "align_inpaint":
        legal = root / "inpaint/legal_edit_mask.png"
        return [
            image,
            vlm,
            root / f"inpaint/{cid}_flux_raw_full.png",
            obj,
            root / "hoi_segment/obj_inpaint_segment/candidates.npz",
            root / "hoi_segment/obj_inpaint_segment/segment_summary.json",
            legal if legal.exists() else hand,
        ]
    if stage == "completion_review" and cfg.get("completion_review", {}).get("policy") == "reshape_gate":
        paths = [
            image,
            vlm,
            hand,
            obj,
            root / "inpaint/model_input.png",
            root / "inpaint/model_output.png",
        ]
        for rel in ("alignment/alignment.json", "hoi_segment/obj_inpaint_segment/segment_summary.json"):
            if (root / rel).is_file():
                paths.append(root / rel)
        return paths
    if stage == "completion_review":
        paths = [
            image,
            vlm,
            hand,
            obj,
            root / f"inpaint/{cid}_flux_raw_full.png",
            root / "hoi_segment/obj_inpaint_segment/segment_summary.json",
        ]
        for rel in ("inpaint/inpaint_roi_meta.json", "alignment/alignment.json"):
            p = root / rel
            if p.is_file():
                paths.append(p)
        return paths
    if stage == "wilor":
        return [image] + ([vlm] if vlm.exists() else [])
    if stage == "hoi_preprocess":
        paths = [image] + original_masks(case)
        c = cfg.get(stage, {})
        if c.get("recipe") == "up_v7aa" and c.get("mask_2x_path"):
            paths.append(case_path(c["mask_2x_path"], case))
        return list(dict.fromkeys(paths))
    if stage == "hoi_reconstruct":
        c = cfg.get(stage, {})
        masks = (
            [hand, obj]
            if c.get("crop_mask", "union") == "union" and hand.is_file() and obj.is_file()
            else original_masks(case)
        )
        alpha = (
            (
                root
                / "hoi_prep"
                / (
                    "alpha_s.npy"
                    if cfg.get("hoi_preprocess", {}).get("recipe", "none") == "up_v7aa"
                    else "alpha_s.png"
                )
            )
            if "hoi_preprocess" in planned_stages
            else prep_alpha(root)
        )
        paths = [
            image,
            *masks,
            root / "hoi_prep/image_s.png",
            root / "hoi_prep/meta.json",
            alpha,
            root / "wilor/selected_hand.obj",
            root / f"wilor/{cid}_cam.json",
        ]
        if c.get("frame_npz"):
            paths.append(case_path(c["frame_npz"], case))
        return list(dict.fromkeys(paths))
    if stage == "hoi_split":
        from ..interaction.hoi_split.settings import options, PROFILE

        settings = options(cfg)
        return [case_path(settings["input_mesh"], case), Path(settings["checkpoint"]), PROFILE]
    if stage == "hoi_fit":
        from ..interaction.hand_mapping.settings import options

        c = options(cfg)
        return [
            case_path(c["union_npz"], case),
            case_path(c["field_npz"], case),
            Path(c["mano_pkl"]),
        ]
    if stage == "hoi_finalize":
        from ..interaction.finalize.backend import source_paths

        return source_paths(case, cfg)
    if stage == "hoi_reshape":
        from ..vision.completion_review.shape_gate import use_split

        if use_split(case, cfg):
            return [
                root / "completion/selection.json",
                root / "hoi_split/object.ply",
                root / "hoi_split/metadata.json",
                root / "hoi_reconstruct/union.npz",
            ]
        c = cfg.get(stage, {})
        source, meta = (
            (root / "completion/selection.json", None)
            if "completion_review" in planned_stages and not case.get("provided", {}).get("object_rgba")
            else object_source(case, cfg)
        )
        return (
            [
                image,
                root / "hoi_reconstruct/union.ply",
                root / "hoi_reconstruct/union.npz",
                root / "hoi_reconstruct/frame.npz",
                source,
                case_path(c.get("split_object", "hoi_split/object.ply"), case),
            ]
            + ([meta] if meta else [])
            + (
                [root / "completion/selection.json"]
                if (root / "completion/selection.json").is_file()
                else []
            )
        )
    raise ValueError(f"Unknown stage {stage}")
