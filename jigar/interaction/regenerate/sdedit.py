from __future__ import annotations


def sdedit(model, image_context, z0, *, start_s: float, noise, steps: int, guidance: float):

    import torch

    if not 0.0 <= start_s <= 1.0:
        raise ValueError("start_s must be in [0, 1]")
    cond = image_context[None] if image_context.dim() == 2 else image_context
    uncond = torch.zeros_like(cond)
    z0 = z0.to(torch.float16)
    noise = noise.to(torch.float16)
    latent = ((1.0 - start_s) * noise.float() + start_s * z0.float()).to(torch.float16)
    n = int(round(steps * (1.0 - start_s)))
    if n == 0:
        return latent
    dt = (1.0 - start_s) / n
    with torch.inference_mode(), model.zeroed_modality_embeddings():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for step in range(n):
                t = torch.full((1,), start_s + step * dt, device=latent.device, dtype=latent.dtype)
                v_cond = model(
                    latent, t, {"main": cond}, render_tokens=None, drop_render=True, drop_image=False
                )
                v_uncond = model(
                    latent, t, {"main": uncond}, render_tokens=None, drop_render=True, drop_image=False
                )
                latent = (latent + dt * (v_uncond + guidance * (v_cond - v_uncond))).to(torch.float16)
                if not bool(torch.all(torch.isfinite(latent))):
                    raise FloatingPointError("The regenerated latent contains NaN or infinity")
    return latent


def make_noise(model, *, seed: int, device):
    import torch

    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(
        1, model.input_size, model.in_channels, generator=g, device=device, dtype=torch.float16
    )
