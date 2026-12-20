from pathlib import Path

from ...pipeline.config import ROOT

DEFAULTS = dict(
    mode="rigid",
    rigid_iters=40,
    rigid_trunc_start_mm=30.0,
    rigid_trunc_mm=12.0,
    rigid_normal_cos=0.0,
    rigid_free_scale=False,
    rigid_scale_from="palm_prox",
    rigid_min_support=50,
    rigid_uncertain_margin=0.1,
    fit_hand_probability_threshold=0.6,
    largest_hand_component=False,
    union_npz="hoi_reconstruct/union.npz",
    field_npz="hoi_split/field.npz",
    mano_pkl=None,
    hand_threshold=0.0,
    uncertain_margin=0.0,
    scale_guard=[0.80, 1.20],
    device="cpu",
)


def options(cfg):
    out = dict(DEFAULTS)
    out.update(cfg.get("hoi_fit", {}))
    if not out.get("mano_pkl"):
        out["mano_pkl"] = cfg.get("hoi_reconstruct", {}).get("mano_pkl")
    if not out["mano_pkl"]:
        raise KeyError("Specify hoi_fit.mano_pkl or hoi_reconstruct.mano_pkl")
    p = Path(out["mano_pkl"]).expanduser()
    out["mano_pkl"] = str(p if p.is_absolute() else ROOT / p)
    if not Path(out["mano_pkl"]).is_file():
        raise FileNotFoundError(f"Missing MANO file {out['mano_pkl']}")
    import math

    probability = out["fit_hand_probability_threshold"]
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not math.isfinite(probability)
        or not 0 < probability < 1
    ):
        raise ValueError("hoi_fit.fit_hand_probability_threshold must be between 0 and 1")
    if not isinstance(out["rigid_free_scale"], bool):
        raise ValueError("rigid_free_scale must be boolean")
    if not isinstance(out["largest_hand_component"], bool):
        raise ValueError("largest_hand_component must be boolean")
    if out["mode"] != "rigid" or out["rigid_free_scale"]:
        raise ValueError("Camera export requires rigid hand fitting at fixed scale")
    return out


def case_path(spec, case):
    path = Path(str(spec).format(id=case["id"])).expanduser()
    return path if path.is_absolute() else Path(case["root"]) / path
