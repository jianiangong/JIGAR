import hashlib
import time
import numpy as np
import torch
from scipy.special import expit
from ...pipeline.io import read_json
from .settings import PROFILE
from .model import load_k


def seed(*items):
    return int.from_bytes(hashlib.sha256(":".join(map(str, items)).encode()).digest()[:4], "little")


def sample_surface(v, f, n, rng):
    triangles = v[f]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(normal, axis=1)
    fi = rng.choice(len(f), n, p=area / area.sum())
    uv = rng.random((n, 2))
    flip = uv.sum(1) > 1
    uv[flip] = 1 - uv[flip]
    p = (
        triangles[fi, 0]
        + uv[:, :1] * (triangles[fi, 1] - triangles[fi, 0])
        + uv[:, 1:] * (triangles[fi, 2] - triangles[fi, 0])
    )
    normals = normal[fi] / np.maximum(area[fi, None], 1e-20)
    return np.concatenate([p, normals], 1).astype(np.float32)


def fixed_normalize(surface, center, scale):
    out = np.asarray(surface, np.float32).copy()
    out[:, :3] = (out[:, :3] - center) / scale
    out[:, 3:] /= np.maximum(np.linalg.norm(out[:, 3:], axis=1, keepdims=True), 1e-8)
    return out


class Predictor:
    def __init__(self, checkpoint, chunk=8192):
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        if chunk <= 0:
            raise ValueError("Query chunk must be positive")
        self.profile = read_json(PROFILE)
        self.net = load_k(checkpoint)
        self.checkpoint, self.chunk = checkpoint, chunk

    def prepare(self, vertices, faces, case_id):
        sf = sample_surface(
            vertices, faces, 16384, np.random.default_rng(seed("deployment-surface-v1", case_id))
        )
        xyz = sf[:, :3].astype(np.float64)
        center = xyz.mean(0)
        scale = float(np.linalg.norm(xyz - center, axis=1).max())
        if not np.isfinite(scale) or scale < 1e-8:
            raise ValueError("Degenerate union geometry")
        inputs = []
        for view in self.profile["views"]:
            k = view["index"]
            pool = (
                sf
                if k == 0
                else sample_surface(
                    vertices,
                    faces,
                    16384,
                    np.random.default_rng(seed("v10-tta-resample-20260907", case_id, k)),
                )
            )
            normalized = fixed_normalize(pool, center, scale)
            rot, shift = np.asarray(view["rotation"], np.float32), np.asarray(view["shift"], np.float32)
            inp = normalized.copy()
            inp[:, :3] = inp[:, :3] @ rot.T + shift
            inp[:, 3:] = inp[:, 3:] @ rot.T
            inputs.append((inp, rot, shift))
        return dict(center=center, scale=scale, surface=sf, inputs=inputs)

    @torch.no_grad()
    def predict(self, prepared, xyz):
        normalized = (xyz - prepared["center"]) / prepared["scale"]
        logits, timings = [], []
        for surface, rotation, shift in prepared["inputs"]:
            torch.cuda.synchronize()
            started = time.perf_counter()
            encoded = self.net.encode(torch.as_tensor(surface, device="cuda", dtype=torch.float32)[None])
            torch.cuda.synchronize()
            encoded_s = time.perf_counter() - started
            query = normalized @ rotation.T + shift
            chunks = []
            for at in range(0, len(query), self.chunk):
                q = torch.as_tensor(query[at : at + self.chunk], device="cuda", dtype=torch.float32)[
                    None
                ]
                chunks.append(self.net.query(encoded, q)[0].cpu().numpy())
            values = np.concatenate(chunks) if chunks else np.empty(0, np.float32)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite K prediction")
            logits.append(values)
            torch.cuda.synchronize()
            timings.append(dict(encode_seconds=encoded_s, total_seconds=time.perf_counter() - started))
            del encoded
        values = np.stack(logits)

        field = expit(values.astype(np.float64)).mean(0) - 0.5
        return field, values, timings
