from __future__ import annotations


def make_initial_latent(model, *, seed: int, device):
    import torch

    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(
        1, model.input_size, model.in_channels, generator=generator, device=device, dtype=torch.float16
    )


def sample(model, image_context, initial_latent, *, render_tokens, steps: int, guidance: float):
    import torch

    cond = image_context[None] if image_context.dim() == 2 else image_context
    uncond = torch.zeros_like(cond)
    latent = initial_latent.clone()
    dt = 1.0 / steps
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for step in range(steps):
                t = torch.full((1,), step / steps, device=latent.device, dtype=latent.dtype)
                v_cond = model(
                    latent,
                    t,
                    {"main": cond},
                    render_tokens=render_tokens,
                    drop_render=False,
                    drop_image=False,
                    active_streams=None,
                    stream_bias=None,
                    drop_partner=False,
                    drop_image_slot=False,
                    photo_slot_override=None,
                )
                v_uncond = model(
                    latent,
                    t,
                    {"main": uncond},
                    render_tokens=render_tokens,
                    drop_render=False,
                    drop_image=False,
                    active_streams=None,
                    stream_bias=None,
                    drop_partner=False,
                    drop_image_slot=False,
                )
                latent = (latent + dt * (v_uncond + guidance * (v_cond - v_uncond))).to(torch.float16)
                if not bool(torch.all(torch.isfinite(latent))):
                    raise FloatingPointError("The denoised JIG latent contains NaN or infinity")
    return latent
