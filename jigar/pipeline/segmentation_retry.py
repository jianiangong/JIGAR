import copy
import shutil
from pathlib import Path
from .io import read_json, write_json, sha
from .cache import fingerprint, cached
from .artifacts import outputs
from .types import PipelineError


def enabled(cfg):
    return (
        cfg.get("completed_segmentation", {}).get("policy") == "two_round"
        and cfg.get("_completed_segmentation_round", 1) == 1
    )


def resolve(group, cfg, code, run_dir, run_fn):
    children = []
    parents = []
    events = []
    for case in group:
        root = Path(case["root"])
        segment = root / "hoi_segment/obj_inpaint_segment"
        align = root / "alignment"
        if not (segment / "segment_summary.json").exists():
            continue
        sel = read_json(segment / "segment_summary.json")["object_selection"]
        if sel.get("description_policy") != "specific_two_round" or sel.get("round") != 1:
            continue
        if cached("align_inpaint", case, fingerprint("align_inpaint", case, cfg, code)):
            continue

        ss = read_json(root / "status/segment_inpaint.json")
        if sel.get("rejected") and sel.get("retained_candidate_count") == 0:
            if ss.get("status") != "failed":
                continue
        else:
            if ss.get("status") != "success" or not (align / "alignment.json").exists():
                continue
            a = read_json(align / "alignment.json")
            if a.get("selection_passed") or not a.get("candidate_evaluations"):
                continue
            if len(a["candidate_evaluations"]) != sel["retained_candidate_count"]:
                continue
        attempt = root / "segmentation_attempts" / run_dir.name
        archive = attempt / "round1"
        archive.mkdir(parents=True)
        for folder in [segment, align, root / "status"]:
            if folder.exists():
                shutil.copytree(folder, archive / folder.name)
        child = attempt / "round2" / case["id"]
        child.mkdir(parents=True)
        files = [
            "VLM_description.json",
            f"inpaint/{case['id']}_flux_raw_full.png",
            "inpaint/inpaint_roi_meta.json",
            "inpaint/legal_edit_mask.png",
            "inpaint/validation.json",
        ]
        image = child / "input" / Path(case["image"]).name
        image.parent.mkdir()
        shutil.copy2(case["image"], image)
        for rel in files:
            if (root / rel).exists():
                dst = child / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / rel, dst)
        shutil.copytree(root / "hoi_segment/original", child / "hoi_segment/original")
        shutil.copy2(segment / "candidates.npz", child / "first_candidates.npz")
        record = dict(case, root=str(child), image=str(image), provided={})
        children.append(record)
        parents.append((case, attempt))
    if not children:
        return events, []
    retry_cfg = copy.deepcopy(cfg)
    retry_cfg["_completed_segmentation_round"] = 2
    # This child runs segmentation and alignment only, with no VLM calls.
    retry_cfg["vlm"].pop("replay_file", None)
    retry_cfg["completion_review"].update(enabled=False, soft_retry=False, policy="legacy")
    try:
        result = run_fn(
            [],
            run_dir / "segmentation_fallback",
            config=retry_cfg,
            stages=["segment_inpaint", "align_inpaint"],
            mode="stage",
            gpu=cfg["_runner_gpu"],
            keep_going=True,
            _prepared_records=children,
        )
    except PipelineError as exc:
        result = exc.summary
    events.append(
        dict(stage="segmentation_second_round", cases=[c["id"] for c in children], summary=result)
    )
    recovered = []
    for (parent, attempt), child in zip(parents, children):
        root = Path(parent["root"])
        cr = Path(child["root"])

        validation_error = None
        try:
            success = cached(
                "align_inpaint", child, fingerprint("align_inpaint", child, retry_cfg, code)
            )
        except (OSError, ValueError) as exc:
            success = False
            validation_error = f"{type(exc).__name__}: {exc}"
        decision = dict(
            accepted=success,
            round=2,
            attempt_dir=str(attempt.relative_to(root)),
            summary=result["summary_path"],
            flux_redrawn=False,
        )
        if validation_error:
            decision["validation_error"] = validation_error
        if success:
            for rel in ["hoi_segment/obj_inpaint_segment", "alignment"]:
                if (root / rel).exists():
                    shutil.rmtree(root / rel)
                shutil.copytree(cr / rel, root / rel)
            alignment = read_json(root / "alignment/alignment.json")
            alignment["segmentation_attempt"] = decision

            alignment["inputs"] = {
                str(root / Path(k).relative_to(cr)) if Path(k).is_relative_to(cr) else k: v
                for k, v in alignment["inputs"].items()
            }
            write_json(root / "alignment/alignment.json", alignment)
            for stage in ["segment_inpaint", "align_inpaint"]:
                old = read_json(cr / "status" / f"{stage}.json")
                write_json(
                    root / "status" / f"{stage}.json",
                    dict(
                        old,
                        fingerprint=fingerprint(stage, parent, cfg, code),
                        outputs={p: sha(root / p) for p in outputs(stage, parent["id"], cfg)},
                        segmentation_attempt=decision,
                    ),
                )
            recovered.append(parent["id"])
        write_json(root / "segmentation_attempts/selection.json", decision)
    return events, recovered
