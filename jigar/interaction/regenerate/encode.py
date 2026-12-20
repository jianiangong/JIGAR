from __future__ import annotations

import numpy as np

from ..jig.vendor_hoi.render_constants import Z_SCALE_FACTOR


def encode_points(vae, pts, nrm, *, device, seed: int = 20260825):

    import torch

    n = len(pts)
    surface = np.concatenate(
        [np.asarray(pts, np.float32), np.asarray(nrm, np.float32), np.zeros((n, 1), np.float32)], axis=1
    )
    t = torch.from_numpy(surface)[None].to(device=device, dtype=torch.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        with torch.random.fork_rng(devices=[torch.device(device).index or 0]):
            torch.manual_seed(seed)
            latents = vae.encode(t, sample_posterior=True)
    return latents.float() * Z_SCALE_FACTOR
