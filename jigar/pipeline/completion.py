import copy
from pathlib import Path
import shutil
from .io import read_json, write_json, sha
from .cache import fingerprint, cached
from .artifacts import outputs
from .types import PipelineError

COMPLETION_STAGES = ("inpaint", "segment_inpaint", "align_inpaint")


def ready(case, cfg, code):
    if not (Path(case["root"]) / "status/completion_review.json").is_file():
        return False
    try:
        sig = fingerprint("completion_review", case, cfg, code)
        return cached("completion_review", case, sig) and (
            read_json(Path(case["root"]) / "completion/selection.json").get("accepted", False)
            or (
                cfg["completion_review"].get("policy") == "reshape_gate"
                and read_json(Path(case["root"]) / "completion/selection.json").get("downstream_route")
                == "split"
            )
        )
    except (OSError, ValueError, KeyError):
        return False


def seal(case, cfg, code):
    root = Path(case["root"])
    selection = read_json(root / "completion/selection.json")
    rels = list(outputs("completion_review", case["id"], cfg))

    for folder in [
        root / "inpaint",
        root / "hoi_segment/obj_inpaint_segment",
        root / "alignment",
        root / "completion",
    ]:
        for p in folder.rglob("*"):
            if p.is_file() and ".tmp" not in p.name:
                rels.append(str(p.relative_to(root)))
    write_json(
        root / "status/completion_review.json",
        dict(
            stage="completion_review",
            case=case["id"],
            status="success"
            if selection.get("accepted") or selection.get("downstream_route") == "split"
            else "failed",
            fingerprint=fingerprint("completion_review", case, cfg, code),
            error=None
            if selection.get("accepted") or selection.get("downstream_route") == "split"
            else selection.get("reason", "No acceptable completion"),
            outputs={r: sha(root / r) for r in sorted(set(rels))},
        ),
    )


def resolve(group, cfg, code, run_dir, run_fn):

    retries = []
    parents = []
    events = []
    for case in group:
        root = Path(case["root"])
        path = root / "completion/review.json"
        if not path.is_file():
            continue
        state = read_json(root / "status/completion_review.json")
        if state.get("status") != "success":
            continue
        review = read_json(path)
        selection = read_json(root / "completion/selection.json")
        if cfg["completion_review"].get("policy") == "reshape_gate":
            seal(case, cfg, code)
            continue
        if selection.get("accepted"):
            seal(case, cfg, code)
            continue
        if review.get("decision") != "retry_soft":
            continue
        from ..vision.vlm.recommendation import resolve_recommendation

        data = read_json(root / "VLM_description.json")
        desc = data["description"]
        rec = resolve_recommendation(
            desc, strategy=cfg["inpaint"].get("description_strategy", "recommended")
        )
        soft = desc.get("soft_description", "").strip()
        if (
            not cfg["completion_review"]["soft_retry"]
            or rec["key"] == "soft_description"
            or soft.casefold() == rec["text"].casefold()
            or not soft
        ):
            selection.update(
                status="rejected", reason="soft_retry_unavailable_or_exhausted", trigger=review["reason"]
            )
            write_json(root / "completion/selection.json", selection)
            seal(case, cfg, code)
            continue
        retry_root = root / "completion/attempts" / run_dir.name / "soft" / case["id"]
        (retry_root / "input").mkdir(parents=True, exist_ok=True)
        image = retry_root / "input" / Path(case["image"]).name
        shutil.copy2(case["image"], image)
        desc["recommended_description_key"] = "soft_description"
        data["recommendation_override"] = {
            "reason": review["reason"],
            "original_key": rec["key"],
            "source_sha256": sha(root / "VLM_description.json"),
        }
        data.pop("recommendation", None)
        write_json(retry_root / "VLM_description.json", data)
        dest = retry_root / "hoi_segment/original"
        shutil.copytree(root / "hoi_segment/original", dest)
        child = dict(
            case,
            root=str(retry_root),
            image=str(image),
            provided={
                "vlm": str(retry_root / "VLM_description.json"),
                "hand_mask": str(dest / "hand_mask.png"),
                "object_mask": str(dest / "object_mask.png"),
            },
        )
        retries.append(child)
        parents.append(case)
        selection.update(status="retry_running", retry_root=str(retry_root.relative_to(root)))
        write_json(root / "completion/selection.json", selection)
    if retries:
        retry_cfg = copy.deepcopy(cfg)
        retry_cfg["completion_review"]["soft_retry"] = False
        try:
            result = run_fn(
                [],
                run_dir / "soft_retry",
                config=retry_cfg,
                stages=[*COMPLETION_STAGES, "completion_review"],
                mode="stage",
                gpu=cfg["_runner_gpu"],
                keep_going=True,
                _prepared_records=retries,
            )
        except PipelineError as exc:
            result = exc.summary
        events.append(
            dict(stage="completion_soft_retry", cases=[c["id"] for c in retries], summary=result)
        )
        for parent, child in zip(parents, retries):
            root = Path(parent["root"])
            cr = Path(child["root"])
            sp = cr / "completion/selection.json"
            child_selection = read_json(sp) if sp.is_file() else {}
            selected = ready(child, retry_cfg, code)
            final = dict(
                accepted=selected,
                status="selected" if selected else "rejected",
                attempt="soft_description",
                retry_root=str(cr.relative_to(root)),
                trigger=read_json(root / "completion/review.json")["reason"],
                requires_manual_review=child_selection.get("requires_manual_review", False),
                reason="soft_retry_accepted" if selected else "soft_retry_failed",
                retry_summary=result["summary_path"],
            )
            if selected:
                final.update(
                    object_rgba=str((cr / "alignment/object_rgba.png").relative_to(root)),
                    alignment=str((cr / "alignment/alignment.json").relative_to(root)),
                )
                final["artifact_hashes"] = {
                    final[k]: sha(root / final[k]) for k in ("object_rgba", "alignment")
                }
            write_json(root / "completion/selection.json", final)
            seal(parent, cfg, code)
    return events
