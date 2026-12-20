from pathlib import Path
import math
import os
import shutil
import tempfile
from ...pipeline.io import read_json, write_json, sha

FILES = {
    "hand.ply": "hoi_fit/hand.ply",
    "hand_standard.ply": "hoi_fit/hand_standard.ply",
    "hand_stage2.ply": "hoi_fit/hand_stage2.ply",
    "hand_fit.npz": "hoi_fit/fit.npz",
    "object.ply": "hoi_reshape/object.ply",
    "object.npz": "hoi_reshape/object.npz",
    "frame.npz": "hoi_reconstruct/frame.npz",
}


def source_paths(case, cfg=None):
    from .wilor_frame import output_frame

    extra = [Path(case["root"]) / "wilor/selected_hand.obj"] if output_frame(cfg) == "wilor" else []
    root = Path(case["root"])
    from ...vision.completion_review.shape_gate import use_split

    if use_split(case, cfg):
        return (
            extra
            + [
                root / p
                for p in list(FILES.values())
                if p.startswith("hoi_fit/") or p.startswith("hoi_reconstruct/")
            ]
            + [
                root / p
                for p in (
                    "hoi_fit/metadata.json",
                    "hoi_split/object.ply",
                    "hoi_split/metadata.json",
                    "hoi_reconstruct/metadata.json",
                    "hoi_reconstruct/union.npz",
                    "completion/selection.json",
                    "completion/review.json",
                    "hoi_reshape/metadata.json",
                )
            ]
        )
    return (
        extra
        + [root / p for p in FILES.values()]
        + [
            root / p
            for p in (
                "hoi_fit/metadata.json",
                "hoi_reshape/metadata.json",
                "hoi_reconstruct/metadata.json",
                "hoi_reconstruct/union.npz",
                "hoi_reconstruct/union.ply",
                "hoi_split/object.ply",
            )
        ]
        + [
            root / p
            for p in ("completion/selection.json", "completion/review.json")
            if (root / p).exists()
        ]
    )


def load_model(cfg, items):
    return None


def run_case(model, case, cfg, *, stage=None):
    root = Path(case["root"])
    out = root / "final"
    from ...vision.completion_review.shape_gate import use_split

    split = use_split(case, cfg)
    sources = source_paths(case, cfg)
    digests = {str(p): sha(p) for p in sources}
    hand = read_json(root / "hoi_fit/metadata.json")
    obj = read_json(root / ("hoi_split/metadata.json" if split else "hoi_reshape/metadata.json"))
    rec = read_json(root / "hoi_reconstruct/metadata.json")
    scale = float(rec["frame"]["scale_k"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid HOI scale_k")
    for value in [hand["scale_k"]] if split else [hand["scale_k"], obj["upstream"]["scale_k"]]:
        if not math.isclose(float(value), scale, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError("Hand/object/union scales differ; rerun corresponding upstream stages")

    union_hash = digests[str(root / "hoi_reconstruct/union.npz")]
    if hand["inputs"].get(str(root / "hoi_reconstruct/union.npz")) != union_hash:
        raise ValueError("Fitted hand does not refer to the current HOI union")
    for name, source in FILES.items():
        if source.startswith("hoi_fit/"):
            expected = hand["artifacts"].get(Path(source).name)
        elif source.startswith("hoi_reshape/"):
            if split:
                continue
            expected = obj.get("artifacts", {}).get(Path(source).name)
        else:
            continue
        if expected != digests[str(root / source)]:
            raise ValueError(f"Upstream hash missing or mismatched: {source}")
    if split:
        if (
            obj.get("input_sha256") != union_hash
            or obj["artifacts"].get("object.ply") != digests[str(root / "hoi_split/object.ply")]
        ):
            raise ValueError("Split object provenance differs from current union")
    else:
        for key, rel in (
            ("union_npz_sha256", "hoi_reconstruct/union.npz"),
            ("union_ply_sha256", "hoi_reconstruct/union.ply"),
            ("split_object_sha256", "hoi_split/object.ply"),
            ("frame_sha256", "hoi_reconstruct/frame.npz"),
        ):
            if obj["upstream"].get(key) != digests[str(root / rel)]:
                raise ValueError(f"Reshaped object provenance differs at {key}; rerun hoi_reshape")
    with tempfile.TemporaryDirectory(prefix=".final-", dir=root) as tmp:
        staging = Path(tmp) / "payload"
        staging.mkdir()
        files = dict(FILES)
        if split:
            files["object.ply"] = "hoi_split/object.ply"
            files.pop("object.npz")
        for name, rel in files.items():
            shutil.copy2(root / rel, staging / name)
        if split:
            import numpy as np
            import trimesh

            mesh = trimesh.load(root / "hoi_split/object.ply", process=False)
            if not len(mesh.vertices) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
                raise ValueError("Invalid split object geometry")
            np.savez_compressed(
                staging / "object.npz",
                V=np.asarray(mesh.vertices, np.float32),
                F=np.asarray(mesh.faces, np.int32),
                scale_k=np.float32(scale),
            )
            files["object.npz"] = "derived from hoi_split/object.ply; V/F/scale_k"
        rigid = hand.get("mode") == "rigid"
        write_json(
            staging / "metadata.json",
            dict(
                schema_version=1,
                case_id=case["id"],
                coordinates="HOI aligned frame shared with hoi_reconstruct/union; no export transform. Not camera coordinates.",
                scale_k=scale,
                mm_per_unit=hand["mm_per_unit"],
                frame_file="frame.npz",
                hand_variants={
                    "hand.ply": "Similarity-aligned conditional hand; shape and articulation unchanged."
                    if rigid
                    else "Final fitted hand including bone scaling (nonstandard MANO).",
                    "hand_standard.ply": "Identical to hand.ply in rigid mode."
                    if rigid
                    else "Standard MANO surface readout of the final fit.",
                    "hand_stage2.ply": "Identical to hand.ply in rigid mode."
                    if rigid
                    else "Stage 2 hand before finger refinement/bone scaling.",
                },
                object_source="split" if split else "reshape",
                hand_fit_mode=hand.get("mode", "full"),
                completion_review=read_json(root / "completion/review.json")
                if (root / "completion/review.json").exists()
                else None,
                object="object.ply is the unchanged split object in the same HOI frame."
                if split
                else "object.ply is the reshaped object in the same HOI frame as all hand variants.",
                seeds=dict(
                    hoi_reconstruct=rec["settings"]["seed"],
                    hoi_reshape=None if split else obj["settings"]["seed"],
                ),
                inputs=digests,
                files={
                    name: dict(source=rel, sha256=sha(staging / name)) for name, rel in files.items()
                },
            ),
        )
        from .wilor_frame import output_frame, convert

        if output_frame(cfg) == "wilor":
            convert(staging, root, hand)
        previous = Path(tmp) / "previous"
        if out.exists():
            os.replace(out, previous)
        try:
            os.replace(staging, out)
        except BaseException:
            if previous.exists():
                os.replace(previous, out)
            raise
