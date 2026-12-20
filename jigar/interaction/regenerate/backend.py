from __future__ import annotations

import time
from pathlib import Path

from ...pipeline.io import sha, write_json

DEFAULTS = dict(
    split_object="hoi_split/object.ply",
    start_s=0.35,
    steps=50,
    guidance_scale=5.5,
    seed=20260825,
    cluster_pitch_mm=0.0,
    vae_repo="tencent/Hunyuan3D-2.1",
    vae_subfolder="hunyuan3d-vae-v2-1",
)


def _cfg(cfg):
    c = dict(DEFAULTS)
    c.update(cfg.get("hoi_reshape", {}))
    for k in ("u0_base", "hy3dshape_root"):
        if not c.get(k):
            raise KeyError(f"Specify hoi_reshape.{k} in the configuration")
    if not 0.0 <= float(c["start_s"]) <= 1.0:
        raise ValueError("hoi_reshape.start_s must be in [0, 1]")
    return c


def load_model(cfg, items):
    from ...vision.completion_review.shape_gate import use_split

    if all(use_split(item["case"], cfg) for item in items):
        return None
    from ..jig.loading import configure_cache

    c = _cfg(cfg)
    configure_cache(c)
    import torch
    from . import loading

    loading.ensure_vendor(c["hy3dshape_root"])
    device = torch.device("cuda:0")
    t0 = time.time()
    model, meta = loading.load_u0_base(c["u0_base"], device)
    encoder = loading.load_encoder(device)
    vae = loading.load_vae(c["vae_repo"], c["vae_subfolder"], device)
    meta.update({"load_seconds": round(time.time() - t0, 1), "u0_base_sha256": sha(Path(c["u0_base"]))})
    return {"model": model, "encoder": encoder, "vae": vae, "device": device, "meta": meta, "cfg": c}


def reshape_case(
    bundle,
    *,
    object_mesh,
    union_mesh,
    cond_hand,
    scale_k,
    cond_image_518,
    start_s,
    steps,
    guidance,
    seed,
    cluster_pitch_mm,
):

    import numpy as np
    import torch
    from . import intake
    from .encode import encode_points
    from .sdedit import make_noise, sdedit
    from ..jig.decode import decode_clean

    model, enc, vae, device = bundle["model"], bundle["encoder"], bundle["vae"], bundle["device"]

    pts, nrm, report = intake.prepare(
        object_mesh, union_mesh, cond_hand, scale_k=scale_k, cluster_pitch_mm=cluster_pitch_mm, seed=seed
    )
    z0 = encode_points(vae, pts, nrm, device=device, seed=seed)

    image = torch.from_numpy(np.asarray(cond_image_518, np.float32) / 255.0 * 2.0 - 1.0)
    context = enc(image.permute(2, 0, 1)[None].to(device))

    noise = make_noise(model, seed=seed, device=device)
    latent = sdedit(
        model,
        context,
        z0,
        start_s=float(start_s),
        noise=noise,
        steps=int(steps),
        guidance=float(guidance),
    )
    mesh, clean_info = decode_clean(vae, latent, device=device)
    report["cleanup"] = clean_info
    report["input_cloud"] = pts
    return mesh, latent, report


def run_case(model, case, cfg, *, stage=None):
    from ...vision.completion_review.shape_gate import use_split

    if use_split(case, cfg):
        from ...pipeline.io import read_json

        root = Path(case["root"])
        write_json(
            root / "hoi_reshape/metadata.json",
            dict(
                status="skipped",
                reason="completion_review",
                object_source="hoi_split/object.ply",
                selection=read_json(root / "completion/selection.json"),
            ),
        )
        return
    import numpy as np
    import trimesh
    from PIL import Image
    from . import intake
    from .guidance import build_condition_image, crop_from_frame, image_stats

    c = model["cfg"]
    root = Path(case["root"])
    cid = case["id"]

    rec = root / "hoi_reconstruct"
    union = trimesh.load(rec / "union.ply", process=False)
    npz = np.load(rec / "union.npz", allow_pickle=False)
    cond_hand = np.asarray(npz["cond_hand"], np.float64)
    scale_k = float(npz["scale_k"])

    from ...pipeline.sources import case_path, object_source

    split_path = case_path(c["split_object"], case)
    obj_mesh = intake.load_object_mesh(split_path)

    rgba, alignment_meta = object_source(case, cfg)
    crop = crop_from_frame(rec / "frame.npz")
    with Image.open(case["image"]) as im:
        original_size = im.size
    cond_img = build_condition_image(
        rgba, crop, original_size=original_size, alignment_meta=alignment_meta
    )

    t0 = time.time()
    mesh, latent, report = reshape_case(
        model,
        object_mesh=obj_mesh,
        union_mesh=union,
        cond_hand=cond_hand,
        scale_k=scale_k,
        cond_image_518=cond_img,
        start_s=c["start_s"],
        steps=c["steps"],
        guidance=c["guidance_scale"],
        seed=c["seed"],
        cluster_pitch_mm=c["cluster_pitch_mm"],
    )

    out = root / "hoi_reshape"
    out.mkdir(exist_ok=True)
    mesh.export(out / "object.ply")
    np.savez_compressed(
        out / "object.npz",
        latent=latent.detach().to("cpu").numpy().astype(np.float16),
        scale_k=np.float32(scale_k),
        V=np.asarray(mesh.vertices, np.float32),
        F=np.asarray(mesh.faces, np.int32),
    )

    cloud = report.pop("input_cloud")
    trimesh.PointCloud(cloud[::10]).export(out / "input_cloud.ply")
    Image.fromarray(cond_img).save(out / "model_input_518.png")

    write_json(
        out / "metadata.json",
        dict(
            model=model["meta"],
            settings={
                k: c[k] for k in ("start_s", "steps", "guidance_scale", "seed", "cluster_pitch_mm")
            },
            upstream=dict(
                split_object=str(split_path),
                split_object_sha256=sha(split_path),
                union_ply=str(rec / "union.ply"),
                union_npz=str(rec / "union.npz"),
                union_ply_sha256=sha(rec / "union.ply"),
                union_npz_sha256=sha(rec / "union.npz"),
                frame_sha256=sha(rec / "frame.npz"),
                object_rgba=str(rgba),
                scale_k=scale_k,
            ),
            intake=report,
            guidance=image_stats(cond_img, rgba),
            mesh=dict(vertices=int(len(mesh.vertices)), faces=int(len(mesh.faces))),
            artifacts={p.name: sha(p) for p in out.iterdir() if p.suffix in (".ply", ".npz", ".png")},
            seconds=round(time.time() - t0, 1),
            outputs=dict(
                object_ply="object.ply",
                object_npz="object.npz (latent/scale_k/V/F)",
                input_cloud="input_cloud.ply (one in ten points)",
                model_input="model_input_518.png",
            ),
        ),
    )
    return {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces))}
