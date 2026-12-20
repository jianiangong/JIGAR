from pathlib import Path
from .io import read_json


def case_path(spec, case):
    p = Path(str(spec).format(id=case["id"])).expanduser()
    return p if p.is_absolute() else Path(case["root"]) / p


def original_masks(case):
    root = Path(case["root"]) / "hoi_segment/original"
    hand, obj = root / "hand_mask.png", root / "object_mask.png"

    if any(case.get("provided", {}).get(k) for k in ("hand_mask", "object_mask")):
        return [hand, obj]
    union = root / "hand_object_mask.png"
    if union.is_file():
        return [union]
    if hand.is_file() or obj.is_file():
        return [hand, obj]
    return [Path(case["image"])]


def prep_alpha(root):
    prep = Path(root) / "hoi_prep"
    meta = read_json(prep / "meta.json")
    return prep / ("alpha_s.npy" if meta["alpha_soft"] else "alpha_s.png")


def object_source(case, cfg):
    root = Path(case["root"])
    if case.get("provided", {}).get("object_rgba"):
        return root / "hoi_segment/obj_inpaint_segment/object_rgba.png", None
    selection = root / "completion/selection.json"
    if selection.exists():
        data = read_json(selection)
        if not data.get("accepted"):
            raise ValueError("Completion has not been accepted; rerun completion_review")
        paths = [(root / data[k]).resolve() for k in ("object_rgba", "alignment")]
        if any(not p.is_relative_to(root.resolve()) for p in paths):
            raise ValueError("Selected completion path escapes case root")
        from .io import sha

        if any(
            data.get("artifact_hashes", {}).get(data[k]) != sha(p)
            for k, p in zip(("object_rgba", "alignment"), paths)
        ):
            raise ValueError("Selected completion assets changed; rerun completion_review")
        return paths[0], paths[1]
    return root / "alignment/object_rgba.png", root / "alignment/alignment.json"
