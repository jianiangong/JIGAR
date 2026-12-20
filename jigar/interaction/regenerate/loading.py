from __future__ import annotations

import sys
from pathlib import Path
from ...project_weights import load_base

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

U0_RENDER_KWARGS = dict(
    render_tokens=1369,
    streams=("front",),
    render_proj=True,
    lora_rank=64,
    lora_targets=("to_q", "to_k", "to_v", "out_proj"),
    union_ffn_adapter=True,
    union_ffn_bottleneck=64,
)
U0_CAPACITY = dict(
    attn1_lora_rank=0, unfreeze_union_adapter=False, ffn_lora_rank=0, ffn_lora_blocks="last6"
)


def ensure_vendor(hy3dshape_root: str | Path) -> None:

    root = str(Path(hy3dshape_root).resolve())
    if not (Path(root) / "hy3dshape" / "models").is_dir():
        raise FileNotFoundError(f"Expected hy3dshape/models inside {root}")
    if root not in sys.path:
        sys.path.insert(0, root)


def load_u0_base(u0_base: str | Path, device):

    import torch
    from ..jig.vendor_hoi.render_denoiser import RenderDenoiser

    model = RenderDenoiser(**U0_ARCH, **U0_RENDER_KWARGS, **U0_CAPACITY)
    base = load_base(u0_base)
    model.load_u0_render_checkpoint(base)
    del base
    return model.to(device=device, dtype=torch.bfloat16).eval(), {
        "u0_base": str(u0_base),
        "incremental": None,
        "note": "U0 base without incremental weights. Render conditioning disabled.",
    }


def load_vae(repo: str, subfolder: str, device):
    from hy3dshape.models.autoencoders import ShapeVAE

    return ShapeVAE.from_pretrained(repo, subfolder=subfolder).to(device).eval().requires_grad_(False)


def load_encoder(device):
    import torch
    from ..jig.vendor_hoi.image_encoder import ImageContextEncoder

    return ImageContextEncoder(device=device, output_dtype=torch.bfloat16)
