from functools import lru_cache
from pathlib import Path
from .io import sha
from ..project_weights import MANIFEST_PATH


def hf_snapshot(repo, env, cache=None):

    direct = Path(repo).expanduser()
    if direct.is_dir():
        return direct
    home = Path(
        env.get("HF_HOME", str(Path(env.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "huggingface"))
    ).expanduser()
    hub = Path(
        cache or env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE") or home / "hub"
    ).expanduser()
    root = hub / ("models--" + repo.replace("/", "--"))
    ref = root / "refs/main"
    return (
        root / "snapshots" / ref.read_text().strip()
        if ref.is_file()
        else root / "snapshots/__missing_main__"
    )


def model_paths(stage, cfg):
    from .config import worker_environment

    env = worker_environment(0)
    c = cfg.get(stage, {})
    if stage in ("hoi_reconstruct", "hoi_reshape") and c.get("hf_home"):
        home = Path(c["hf_home"]).expanduser()
        hub = str(home / "hub")
        env.update(HF_HOME=str(home), HF_HUB_CACHE=hub, HUGGINGFACE_HUB_CACHE=hub)
    if stage in ("vlm", "completion_review") and cfg["vlm"].get("replay_file"):
        return [Path(cfg["vlm"]["replay_file"])]
    if stage in ("segment_original", "segment_inpaint"):
        home = cfg.get("sam3_home")
        root = hf_snapshot("facebook/sam3", env, Path(home) / "hub" if home else None)
        return [root / "sam3.pt", root / "config.json"]
    if stage == "inpaint":
        return [hf_snapshot(c["model"], env, Path(c["hf_home"]) / "hub")]
    if stage == "hoi_fit":
        from .config import ROOT

        p = Path(c.get("mano_pkl") or cfg["hoi_reconstruct"]["mano_pkl"]).expanduser()
        return [p if p.is_absolute() else ROOT / p]
    if stage in ("hoi_reconstruct", "hoi_reshape"):
        paths = [c[k] for k in ("checkpoint", "u0_base", "mano_pkl") if c.get(k)]
        paths.append(MANIFEST_PATH)
        paths = [Path(p).expanduser() for p in paths]
        repo = c.get("vae_repo", "tencent/Hunyuan3D-2.1")
        sub = c.get("vae_subfolder", "hunyuan3d-vae-v2-1")
        local = Path(env.get("HY3DGEN_MODELS", "~/.cache/hy3dgen")).expanduser() / repo / sub
        paths.extend(
            [
                local if local.is_dir() else hf_snapshot(repo, env) / sub,
                hf_snapshot("facebook/dinov2-large", env),
            ]
        )
        return paths
    if stage == "hoi_split":
        from ..interaction.hoi_split.settings import PROFILE, options

        return [Path(options(cfg)["checkpoint"]), PROFILE, MANIFEST_PATH]
    if stage == "wilor":
        root = Path(cfg["wilor"]["repo"]) / "pretrained_models"
        files = [root / name for name in ("wilor_final.ckpt", "model_config.yaml", "detector.pt")]
        return files + [
            root.parent / "mano_data" / name for name in ("MANO_RIGHT.pkl", "mano_mean_params.npz")
        ]
    return []


@lru_cache(maxsize=256)
def _file_digest(path, size, mtime, ctime):
    return sha(path)


def file_digest(path):
    st = path.stat()
    return _file_digest(str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def identities(stage, cfg):
    result = []
    for p in model_paths(stage, cfg):
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        for x in files:
            if not x.is_file():
                result.append([str(x), "missing"])
                continue
            result.append([str(x), file_digest(x)])
    return result
