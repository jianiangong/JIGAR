from pathlib import Path
from ...pipeline.config import ROOT

PROFILE = Path(__file__).with_name("inference.json")


def options(cfg):
    out = dict(
        checkpoint="weights/jigar/split.safetensors",
        input_mesh="hoi_reconstruct/union.npz",
        chunk=8192,
        closed=False,
        threshold=0.65,
    )
    out.update(cfg.get("hoi_split", {}))
    checkpoint = Path(out["checkpoint"]).expanduser()
    out["checkpoint"] = str(checkpoint if checkpoint.is_absolute() else ROOT / checkpoint)
    if isinstance(out["chunk"], bool) or not isinstance(out["chunk"], int) or out["chunk"] <= 0:
        raise ValueError("hoi_split.chunk must be a positive integer")
    if not isinstance(out["closed"], bool):
        raise ValueError("hoi_split.closed must be a boolean")
    out["threshold"] = validate_threshold(out["threshold"])
    return out


def case_path(spec, case):
    path = Path(str(spec).format(id=case["id"])).expanduser()
    return path if path.is_absolute() else Path(case["root"]) / path


def validate_threshold(value):
    import math

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 < value < 1
    ):
        raise ValueError("hoi_split.threshold must be finite and strictly between 0 and 1")
    return float(value)
