from __future__ import annotations

from .vendor_hoi.render_constants import Z_SCALE_FACTOR, DECODE_BOUNDS, DECODE_OCTREE, DECODE_MC_LEVEL
from .vendor_hoi.mesh_cleanup import drop_small_components


def extract_surface(grid_logits, *, bounds, mc_level, octree_resolution, **kwargs):
    """Map the first and last grid nodes exactly onto the two box boundaries."""
    from types import SimpleNamespace
    import numpy as np
    from skimage.measure import marching_cubes

    results = []
    for grid in grid_logits:
        cells = np.array(grid.shape, dtype=np.float64) - 1
        if not np.all(cells == octree_resolution):
            raise ValueError(f"Expected {octree_resolution} cells per axis, received {grid.shape} nodes")
        vertices, faces, _, _ = marching_cubes(grid.cpu().numpy(), level=mc_level, method="lewiner")
        xyz = vertices / cells * (2.0 * bounds) - bounds
        results.append(
            SimpleNamespace(mesh_v=xyz.astype(np.float32), mesh_f=np.ascontiguousarray(faces))
        )
    return results


def decode(vae, latent_scaled, *, device):
    import numpy as np
    import torch
    import trimesh

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        decoded = vae.decode((latent_scaled / Z_SCALE_FACTOR).to(torch.float16))
        vae.surface_extractor = extract_surface
        out = vae.latents2mesh(
            decoded,
            bounds=DECODE_BOUNDS,
            octree_resolution=DECODE_OCTREE,
            mc_level=DECODE_MC_LEVEL,
            num_chunks=8000,
            mc_algo="mc",
            enable_pbar=False,
        )
    item = out[0] if isinstance(out, list) else out
    if item is None or item.mesh_v is None or len(item.mesh_v) == 0:
        raise RuntimeError("Marching cubes returned an empty surface")
    return trimesh.Trimesh(
        vertices=np.asarray(item.mesh_v, dtype=np.float64),
        faces=np.asarray(item.mesh_f, dtype=np.int64)[:, ::-1],
        process=False,
    )


def decode_clean(vae, latent, *, device):
    mesh, info = drop_small_components(decode(vae, latent, device=device))
    return mesh, info
