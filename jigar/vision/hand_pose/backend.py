from __future__ import annotations
import os
from pathlib import Path
from types import SimpleNamespace
from ...pipeline.io import write_json


def load_model(cfg, items):
    from . import wilor

    c = cfg["wilor"]
    repo = Path(c["repo"])
    os.chdir(repo)
    modules = wilor.import_wilor_modules(repo)
    torch = modules["torch"]
    model, model_cfg = modules["load_wilor"](
        checkpoint_path=str(repo / "pretrained_models/wilor_final.ckpt"),
        cfg_path=str(repo / "pretrained_models/model_config.yaml"),
    )
    model = model.to("cuda").eval()
    detector = modules["YOLO"](str(repo / "pretrained_models/detector.pt")).to("cuda")
    renderer = modules["Renderer"](model_cfg, faces=model.mano.faces)
    return dict(modules=modules, model=model, model_cfg=model_cfg, detector=detector, renderer=renderer)


def run_case(model, case, cfg, *, stage=None):
    from . import wilor, hand_common
    import torch
    import trimesh

    root = Path(case["root"])
    out = root / "wilor"
    c = cfg["wilor"]

    import shutil

    if out.exists():
        shutil.rmtree(out)
    args = SimpleNamespace(
        **{k: v for k, v in c.items() if k != "repo"}, save_mesh=True, hand_mask_subdir="hand_mask"
    )
    wilor.run_wilor_on_image(args=args, image_path=Path(case["image"]), output_dir=out, **model)
    source = hand_common.select_hand_obj(
        out, case["id"], image_path=Path(case["image"]), results_root=root.parent
    )
    selected = hand_common.write_selected_hand_copy(
        source, out, metadata_filename="selected_hand.json", backend="wilor"
    )
    mesh = trimesh.load(selected, force="mesh", process=False)
    import numpy as np

    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("Invalid WiLoR mesh")
    mesh.export(out / "hand.ply")
    mesh.export(out / "hand.glb")
    payload = torch.load(out / f"{case['id']}.pt", map_location="cpu", weights_only=False)

    def portable(v):
        if isinstance(v, dict):
            return {k: portable(x) for k, x in v.items()}
        if hasattr(v, "tolist"):
            return v.tolist()
        return v

    write_json(out / "parameters.json", portable(payload))
    write_json(
        out / "metadata.json",
        dict(
            backend="WiLoR",
            settings=c,
            selected_candidate=source.name,
            vertices=len(mesh.vertices),
            faces=len(mesh.faces),
            bounds=mesh.bounds.tolist(),
            coordinates="OpenGL camera frame: predicted camera-space vertices rotated 180 degrees about X; +X right, +Y up, camera looks along -Z. Independent of HY3D.",
            camera_space_to_export=[[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
            camera_file=f"{case['id']}_cam.json",
            parameters_file="parameters.json",
            registered_to_object=False,
            textured=False,
        ),
    )
