import hashlib
import json
from pathlib import Path
from .config import ROOT
from .artifacts import ENVIRONMENTS, inputs
from .io import read_json, sha


def code_digest():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "jigar").rglob("*.py")):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def fingerprint(stage, case, cfg, code):

    section = stage if stage in cfg else ENVIRONMENTS[stage]
    from .resources import identities

    settings = cfg[section]
    if stage == "segment_inpaint":
        settings = {
            **settings,
            "description_strategy": cfg["inpaint"].get("description_strategy", "recommended"),
            "completed_segmentation": cfg.get("completed_segmentation", {}),
            "round": cfg.get("_completed_segmentation_round", 1),
        }
    if stage == "completion_review":
        settings = {
            k: cfg[k]
            for k in (
                "vlm",
                "inpaint",
                "segment",
                "align_inpaint",
                "completion_review",
                "completed_segmentation",
            )
        }

    model_files = identities(stage, cfg)
    if stage == "completion_review":
        settings = {**settings, "environments": cfg["environments"]}
        model_files = {
            s: identities(s, cfg)
            for s in ("inpaint", "segment_inpaint", "align_inpaint", "completion_review")
        }
    values = {
        "stage": stage,
        "settings": settings,
        "python": cfg["environments"][ENVIRONMENTS[stage]],
        "model_files": model_files,
        "code": code,
        "inputs": [(str(p), sha(p)) for p in inputs(stage, case, cfg)],
    }
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def cached(stage, case, signature):
    root = Path(case["root"])
    path = root / "status" / f"{stage}.json"
    if not path.exists():
        return False
    try:
        state = read_json(path)
        return (
            state["status"] == "success"
            and state["fingerprint"] == signature
            and all(
                (root / p).is_file() and sha(root / p) == digest
                for p, digest in state["outputs"].items()
            )
        )
    except (KeyError, ValueError, OSError):
        return False
