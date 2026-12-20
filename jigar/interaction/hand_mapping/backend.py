from pathlib import Path
from .settings import options, case_path
from ...pipeline.io import write_json, sha


def load_model(cfg, items):
    c = options(cfg)
    from .rigid import topology

    return {"topology": topology(c["mano_pkl"]), "settings": c}


def run_case(model, case, cfg, *, stage=None):
    import numpy as np
    import trimesh
    from .intake import load_case

    c = model["settings"]
    union = case_path(c["union_npz"], case)
    field = case_path(c["field_npz"], case)
    data = load_case(
        union,
        field,
        threshold=c["hand_threshold"],
        margin=0.0,
        probability_threshold=c["fit_hand_probability_threshold"],
        largest_hand_component=c["largest_hand_component"],
    )
    from .rigid import align

    faces = np.asarray(model["topology"]["faces"], np.int64)
    v, rep = align(data, c, model["topology"])
    v = np.asarray(v, np.float32)

    art = dict(
        v=v,
        v_std=v.copy(),
        v_stage2=v.copy(),
        bone_scale=np.ones(15, np.float32),
        regions=np.full(len(data["V"]), -1, np.int8),
        thickness=np.zeros(len(data["V"]), np.float32),
    )
    report = dict(data["report"])
    report.update(rigid=rep)
    out = Path(case["root"]) / "hoi_fit"
    out.mkdir(exist_ok=True)
    for key, name in [
        ("v", "hand.ply"),
        ("v_std", "hand_standard.ply"),
        ("v_stage2", "hand_stage2.ply"),
    ]:
        if art[key].shape != (778, 3) or not np.isfinite(art[key]).all():
            raise ValueError(f"Invalid fitted {key}")
        trimesh.Trimesh(art[key], faces, process=False).export(out / name)
    np.savez_compressed(out / "fit.npz", **art, faces=faces, scale_k=np.float32(data["scale_k"]))
    hand_note = "The rigid fit preserves the shape and articulation of the conditional hand."
    write_json(
        out / "metadata.json",
        dict(
            settings=c,
            report=report,
            mode=c["mode"],
            inputs={str(p): sha(p) for p in (union, field, Path(c["mano_pkl"]))},
            coordinates="Same aligned frame as hoi_reconstruct/union.npz; no export transform",
            scale_k=data["scale_k"],
            mm_per_unit=data["mm_per_unit"],
            hand=hand_note,
            hand_standard="Identical to hand.ply in rigid mode.",
            artifacts={p.name: sha(p) for p in out.iterdir() if p.suffix in (".ply", ".npz")},
        ),
    )
