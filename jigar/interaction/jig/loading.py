from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from ...project_weights import MANIFEST, load_base, load_project


def configure_cache(settings):

    if settings.get("hf_home"):
        import os

        home = str(Path(settings["hf_home"]).expanduser().resolve())
        hub = str(Path(home) / "hub")
        os.environ.update(
            HF_HOME=home, HF_HUB_CACHE=hub, HUGGINGFACE_HUB_CACHE=hub, TRANSFORMERS_CACHE=hub
        )


U0_ARCH = dict(
    input_size=4096,
    in_channels=64,
    hidden_size=2048,
    context_dim=1024,
    depth=21,
    num_heads=16,
    qk_norm=True,
    text_len=1370,
    with_decoupled_ca=False,
    use_attention_pooling=False,
    qk_norm_type="rms",
    qkv_bias=False,
    use_pos_emb=False,
    num_moe_layers=6,
    num_experts=8,
    moe_top_k=2,
)


def ensure_vendor(hy3dshape_root: str | Path) -> None:

    root = str(Path(hy3dshape_root).resolve())
    if not (Path(root) / "hy3dshape" / "models").is_dir():
        raise FileNotFoundError(f"Expected hy3dshape/models inside {root}")
    if root not in sys.path:
        sys.path.insert(0, root)


def config_sha256(config) -> str:

    text = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_render_model(checkpoint: str | Path, u0_base: str | Path, device):
    import torch
    from .vendor_hoi.render_denoiser import RenderDenoiser
    from .vendor_hoi.gradient_router import route_gradients
    from .vendor_hoi.strict_load import strict_load_trainable

    checkpoint = Path(checkpoint)
    incremental = load_project(checkpoint)
    run_config = MANIFEST["jig"]
    render_kwargs = dict(run_config["model"]["render"])
    render_kwargs["streams"] = tuple(render_kwargs["streams"])
    render_kwargs["lora_targets"] = tuple(render_kwargs["lora_targets"])
    capacity = dict(run_config["capacity"])
    model = RenderDenoiser(**U0_ARCH, **render_kwargs, **capacity)
    base = load_base(u0_base)
    model.load_u0_render_checkpoint(base)
    del base
    route_gradients(model)
    strict_load_trainable(model, incremental)
    meta = {
        "checkpoint": str(checkpoint),
        "config_sha256": config_sha256(run_config),
        "lighting": str(run_config.get("render", {}).get("lighting", "now")),
        "far_mode": str(run_config.get("render", {}).get("far_mode", "reflect")),
        "streams": list(render_kwargs["streams"]),
        "trainable_dtype": str(next(iter(incremental.values())).dtype).removeprefix("torch."),
    }
    del incremental
    return model.to(device=device, dtype=torch.bfloat16).eval(), meta


def load_vae(repo: str, subfolder: str, device):
    from hy3dshape.models.autoencoders import ShapeVAE

    return ShapeVAE.from_pretrained(repo, subfolder=subfolder).to(device).eval().requires_grad_(False)


def load_encoder(device):
    import torch
    from .vendor_hoi.image_encoder import ImageContextEncoder

    return ImageContextEncoder(device=device, output_dtype=torch.bfloat16)
