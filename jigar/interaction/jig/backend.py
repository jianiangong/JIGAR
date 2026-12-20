from __future__ import annotations

import json
import time
from pathlib import Path

from ...pipeline.io import sha, write_json

DEFAULTS = dict(
    steps=20,
    guidance_scale=5.5,
    seed=20260819,
    crop_mask="union",
    vae_repo="tencent/Hunyuan3D-2.1",
    vae_subfolder="hunyuan3d-vae-v2-1",
)


def _cfg(cfg):
    c = dict(DEFAULTS)
    c.update(cfg.get("hoi_reconstruct", {}))
    for k in ("checkpoint", "u0_base", "hy3dshape_root", "mano_pkl"):
        if not c.get(k):
            raise KeyError(f"Specify hoi_reconstruct.{k} in the configuration")
    return c


def load_model(cfg, items):
    from . import loading

    c = _cfg(cfg)
    loading.configure_cache(c)
    import torch
    from .mano import ManoTopology

    loading.ensure_vendor(c["hy3dshape_root"])
    device = torch.device("cuda:0")
    t0 = time.time()
    model, meta = loading.load_render_model(c["checkpoint"], c["u0_base"], device)
    encoder = loading.load_encoder(device)
    vae = loading.load_vae(c["vae_repo"], c["vae_subfolder"], device)
    mano = ManoTopology(c["mano_pkl"])
    meta.update(
        {
            "load_seconds": round(time.time() - t0, 1),
            "u0_base": str(c["u0_base"]),
            "checkpoint_sha256": sha(Path(c["checkpoint"])),
            "mano_pkl": str(c["mano_pkl"]),
        }
    )
    return {
        "model": model,
        "encoder": encoder,
        "vae": vae,
        "mano": mano,
        "device": device,
        "meta": meta,
        "cfg": c,
    }


def reconstruct_case(
    bundle,
    *,
    image_s,
    alpha_s,
    scale,
    hand_verts_cam,
    K,
    union_mask,
    image_size_wh,
    steps,
    guidance,
    seed,
    condition_source="wilor_estimated_mano",
    frame=None,
    input_observer=None,
):

    import numpy as np
    import torch
    import trimesh
    from .frame_builder import build_frame, frame_arrays
    from .imaging import composite_white, crop_for_model
    from .sampling import make_initial_latent, sample
    from .decode import decode_clean
    from .vendor_hoi.condition import RenderConditionBuilder

    model, enc, vae, mano, device = (
        bundle["model"],
        bundle["encoder"],
        bundle["vae"],
        bundle["mano"],
        bundle["device"],
    )
    meta = bundle["meta"]
    v778 = np.asarray(hand_verts_cam, np.float64)[:778]
    joints = mano.joints21(v778)
    v779, f1554, cap_mask, _ = mano.capped(v778)
    if frame is None:
        frame = build_frame(joints, v779, K, union_mask, condition_source=condition_source)
    if "verts_aligned" not in frame:
        c2a = np.linalg.inv(np.asarray(frame["condition_aligned_to_cam"], np.float64))
        frame["verts_aligned"] = (np.c_[v779, np.ones(len(v779))] @ c2a.T)[:, :3]
    v_al = np.asarray(frame["verts_aligned"], np.float32)
    hand = trimesh.Trimesh(vertices=v_al, faces=f1554, process=False)
    v = np.asarray(hand.vertices, np.float32)
    n = np.asarray(hand.vertex_normals, np.float32)

    crop_img = crop_for_model(
        composite_white(image_s, alpha_s), frame.get("crop_for_image", frame["crop"]), scale
    )
    image = torch.from_numpy(np.asarray(crop_img, np.float32) / 255.0 * 2.0 - 1.0)
    context = enc(image.permute(2, 0, 1)[None].to(device))

    builder = RenderConditionBuilder(
        enc,
        f1554,
        device=device,
        value_range=(-1.0, 1.0),
        lighting=meta["lighting"],
        far_mode=meta["far_mode"],
    )
    T = torch.from_numpy(frame["condition_aligned_to_cam"].astype(np.float32))[None].to(device)
    o2c = torch.from_numpy(frame["orig_to_crop_pixels"].astype(np.float32))[None].to(device)
    cam = torch.tensor([list(map(float, K))], dtype=torch.float32, device=device)
    render_images = {}

    def capture(stream, tensor):
        render_images[stream] = tensor.detach().cpu().numpy().copy()

    tokens = builder.build(
        torch.from_numpy(v)[None].to(device),
        torch.from_numpy(n)[None].to(device),
        T,
        cam,
        o2c,
        streams=tuple(model.streams),
        image_sink=capture if input_observer is not None else None,
    )
    if input_observer is not None:
        input_observer(dict(image=image.permute(2, 0, 1)[None].numpy().copy(), **render_images))
    initial = make_initial_latent(model, seed=seed, device=device)
    latent = sample(model, context, initial, render_tokens=tokens, steps=steps, guidance=guidance)
    mesh, clean_info = decode_clean(vae, latent, device=device)
    return (
        mesh,
        latent,
        frame,
        v_al,
        {"crop_image": crop_img, "clean_info": clean_info, "cap_face_mask": cap_mask},
    )


def run_case(model, case, cfg, *, stage=None):
    import numpy as np
    from PIL import Image
    from .frame_builder import load_wilor_hand, frame_arrays
    from .imaging import load_prep

    c = model["cfg"]
    root = Path(case["root"])
    cid = case["id"]
    prep = root / "hoi_prep"
    wilor = root / "wilor"
    seg = root / "hoi_segment" / "original"
    image_s, alpha_s, scale = load_prep(prep)
    with Image.open(case["image"]) as im:
        W, H = im.size
    verts, K = load_wilor_hand(wilor, cid, W, H)

    from ...pipeline.sources import original_masks, case_path

    paths = original_masks(case)
    if c["crop_mask"] == "union" and all(
        (seg / name).is_file() for name in ("hand_mask.png", "object_mask.png")
    ):
        with Image.open(seg / "hand_mask.png") as im:
            hm = np.asarray(im.convert("L")) > 127
        with Image.open(seg / "object_mask.png") as im:
            om = np.asarray(im.convert("L")) > 127
        union = hm | om
    elif len(paths) == 2:
        with Image.open(paths[0]) as im:
            hm = np.asarray(im.convert("L")) > 127
        with Image.open(paths[1]) as im:
            om = np.asarray(im.convert("L")) > 127
        union = hm | om
    else:
        with Image.open(paths[0]) as im:
            union = (
                np.asarray(im.getchannel("A") if paths[0] == Path(case["image"]) else im.convert("L"))
                > 127
            )
    if union.shape != (H, W) or not union.any():
        raise ValueError("HOI crop mask must match original canvas and contain foreground")

    frame_override = None
    tpl = c.get("frame_npz")
    if tpl:
        from .frame_builder import load_frame_override

        frame_override = load_frame_override(case_path(tpl, case))
    out = root / "hoi_reconstruct"
    out.mkdir(exist_ok=True)
    from .input_assets import save_inputs

    t0 = time.time()
    mesh, latent, frame, v_al, extras = reconstruct_case(
        model,
        image_s=image_s,
        alpha_s=alpha_s,
        scale=scale,
        hand_verts_cam=verts,
        K=K,
        union_mask=union,
        image_size_wh=(W, H),
        steps=int(c["steps"]),
        guidance=float(c["guidance_scale"]),
        seed=int(c["seed"]),
        frame=frame_override,
        input_observer=lambda images: save_inputs(out, images),
    )
    out = root / "hoi_reconstruct"
    out.mkdir(exist_ok=True)
    mesh.export(out / "union.ply")
    np.savez_compressed(
        out / "union.npz",
        latent=latent.detach().to("cpu").numpy().astype(np.float16),
        scale_k=np.float32(frame["scale_k"]),
        V=np.asarray(mesh.vertices, np.float32),
        F=np.asarray(mesh.faces, np.int32),
        cond_hand=v_al.astype(np.float32),
    )
    np.savez(out / "frame.npz", **frame_arrays(frame))
    Image.fromarray(extras["crop_image"]).save(out / "model_input_518.png")
    write_json(
        out / "metadata.json",
        dict(
            model=model["meta"],
            settings={k: c[k] for k in ("steps", "guidance_scale", "seed", "crop_mask")},
            inputs=dict(
                image=str(case["image"]),
                prep_dir=str(prep),
                wilor_dir=str(wilor),
                scale=scale,
                intrinsics_px=[float(x) for x in K],
                image_size_wh=[W, H],
            ),
            frame=dict(
                scale_k=float(frame["scale_k"]),
                crop_half_size_px=float(frame["crop_half_size_px"]),
                weakpersp_scale=float(frame["weakpersp_scale"]),
                joint_reprojection_rmse=float(frame["joint_reprojection_rmse"]),
            ),
            mesh=dict(
                vertices=int(len(mesh.vertices)),
                faces=int(len(mesh.faces)),
                cleanup=extras["clean_info"],
            ),
            seconds=round(time.time() - t0, 1),
            outputs=dict(
                union_ply="union.ply",
                union_npz="union.npz (latent/scale_k/V/F/cond_hand)",
                frame_npz="frame.npz",
                model_input="model_input_518.png",
                render_front="render_front_518.png",
                render_far="render_far_518.png",
                exact_model_inputs="model_inputs.npz",
                model_input_metadata="model_inputs.json",
            ),
        ),
    )
    return {"vertices": int(len(mesh.vertices))}
