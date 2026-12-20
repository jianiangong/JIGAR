from pathlib import Path
from shutil import which
from .config import worker_environment
from .artifacts import ENVIRONMENTS, outputs, inputs, resolved_stages
from .resources import file_digest, model_paths
from ..project_weights import valid_cache, verify_file


def readable_asset(path):

    p = Path(path)
    if not p.exists():
        return False
    try:
        files = [x for x in p.rglob("*") if x.is_file()] if p.is_dir() else [p]
        if not files:
            return False
        for file in files:
            with file.open("rb") as stream:
                stream.read(1)
        return True
    except OSError:
        return False


def doctor(cfg, stages):
    stages = resolved_stages(stages)
    if "completion_review" in stages and cfg["completion_review"]["soft_retry"]:
        stages = list(dict.fromkeys([*stages, "inpaint", "segment_inpaint", "align_inpaint"]))
    checks = {}
    for stage in stages:
        checks[f"{stage}.python"] = bool(which(cfg["environments"][ENVIRONMENTS[stage]]))
        for p in model_paths(stage, cfg):
            checks[f"{stage}.asset:{p}"] = readable_asset(p)
        if not cfg["vlm"].get("replay_file") and (
            stage == "vlm" or (stage == "completion_review" and cfg["completion_review"]["enabled"])
        ):
            checks[stage + ".credential"] = bool(worker_environment(0).get(cfg["vlm"]["api_key_env"]))
        if stage in ("hoi_reconstruct", "hoi_reshape"):
            checks[f"{stage}.hy3dshape_root"] = (
                Path(cfg[stage]["hy3dshape_root"]) / "hy3dshape/models"
            ).is_dir()
            base = Path(cfg[stage]["u0_base"])
            checks[f"{stage}.local_model (run prepare_weights.py)"] = valid_cache(base, file_digest)
        if stage in ("hoi_reconstruct", "hoi_split"):
            path = Path(cfg[stage]["checkpoint"])
            try:
                verify_file(path, file_digest)
            except (ValueError, OSError):
                checks[f"{stage}.checkpoint_hash:{path}"] = False
            else:
                checks[f"{stage}.checkpoint_hash:{path}"] = True
    return checks


def plan(records, output, cfg, stages):

    from .types import Case

    stages = resolved_stages(stages)
    rows = []
    seen = set()
    for entry in records:
        c = (
            entry
            if isinstance(entry, Case)
            else Case(**entry)
            if isinstance(entry, dict)
            else Case(entry)
        )
        image = Path(c.image).expanduser().resolve()
        cid = c.id or image.stem
        import re

        if (
            not isinstance(cid, str)
            or not re.fullmatch(r"[\w-][\w.-]*", cid)
            or cid in {".", "..", "_runs", "latest_run.json"}
        ):
            raise ValueError(f"Unsafe case id: {cid!r}")
        root = Path(output).expanduser().resolve() / cid
        if cid in seen:
            raise ValueError(f"Duplicate case ID: {cid}")
        seen.add(cid)
        provided = {
            k: str(Path(getattr(c, k)).expanduser().resolve())
            for k in ("vlm", "hand_mask", "object_mask", "inpaint_image", "object_rgba")
            if getattr(c, k)
        }
        missing = [str(p) for p in [image, *map(Path, provided.values())] if not p.is_file()]
        case = dict(id=cid, image=str(image), root=str(root), provided=provided)
        generated = set()
        mappings = dict(
            vlm="VLM_description.json",
            hand_mask="hoi_segment/original/hand_mask.png",
            object_mask="hoi_segment/original/object_mask.png",
            inpaint_image=f"inpaint/{cid}_flux_raw_full.png",
            object_rgba="hoi_segment/obj_inpaint_segment/object_rgba.png",
        )
        generated.update(root / mappings[k] for k in provided)
        for stage in stages:
            row = dict(case=cid, stage=stage, outputs=[str(root / p) for p in outputs(stage, cid, cfg)])
            try:
                previous = stages[: stages.index(stage)]
                needed = inputs(stage, case, cfg, planned_stages=previous)
                if stage == "hoi_reconstruct" and "hoi_preprocess" in previous:
                    row["deferred"] = (
                        "alpha metadata/contents will be validated after planned hoi_preprocess"
                    )
                if (
                    stage == "hoi_reshape"
                    and "completion_review" in previous
                    and not provided.get("object_rgba")
                ):
                    row["deferred"] = (
                        "selected RGBA and its alignment metadata will be validated after planned completion_review"
                    )
                row["missing_inputs"] = [
                    str(p) for p in needed if not p.is_file() and p not in generated
                ]
                row["planned_inputs"] = [str(p) for p in needed if p in generated]
            except FileNotFoundError as exc:
                if stage == "hoi_reconstruct" and "hoi_preprocess" in stages[: stages.index(stage)]:
                    row["deferred"] = (
                        "alpha format/contents will be validated after planned hoi_preprocess"
                    )
                else:
                    row["missing_inputs"] = [str(exc)]
            row["missing_external_inputs"] = missing
            generated.update(root / p for p in outputs(stage, cid, cfg))
            rows.append(row)
    return rows
