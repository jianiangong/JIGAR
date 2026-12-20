from pathlib import Path
from .settings import options, case_path


def load_model(cfg, items):
    from .inference import Predictor

    c = options(cfg)
    return Predictor(c["checkpoint"], chunk=c["chunk"])


def run_case(model, case, cfg, *, stage):
    from .engine import split_file

    c = options(cfg)
    return split_file(
        model,
        case_path(c["input_mesh"], case),
        Path(case["root"]) / "hoi_split",
        case_id=case["id"],
        closed=c["closed"],
        overwrite=True,
        threshold=c["threshold"],
    )
