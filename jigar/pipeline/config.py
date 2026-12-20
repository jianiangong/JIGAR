import os
from pathlib import Path
from .io import read_json

ROOT = Path(__file__).resolve().parents[2]


def merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def configuration(path=None):
    cfg = read_json(ROOT / "jigar/default.json")
    if path:
        merge(cfg, path if isinstance(path, dict) else read_json(path))
    for section in (
        "wilor",
        "inpaint",
        "hoi_reconstruct",
        "hoi_reshape",
        "hoi_fit",
        "hoi_split",
        "vlm",
    ):
        for k in (
            "repo",
            "model_path",
            "cache_root",
            "checkpoint",
            "u0_base",
            "mano_pkl",
            "hf_home",
            "hy3dshape_root",
            "replay_file",
        ):
            value = cfg[section].get(k)
            if value:
                path_value = Path(value).expanduser()
                if not path_value.is_absolute():
                    path_value = ROOT / path_value
                cfg[section][k] = str(path_value)
    cfg["environments"] = {key: os.path.expanduser(value) for key, value in cfg["environments"].items()}
    if cfg["vlm"].get("replay_file") and (
        not cfg["completion_review"]["enabled"]
        or cfg["completion_review"].get("policy") != "reshape_gate"
    ):
        raise ValueError("Frozen VLM replay requires the enabled reshape_gate policy")
    if cfg["inpaint"].get("description_strategy", "recommended") not in ("recommended", "soft"):
        raise ValueError("inpaint.description_strategy must be recommended or soft")
    c = cfg["completed_segmentation"]
    if c["policy"] not in ("two_round", "legacy"):
        raise ValueError("Invalid completed_segmentation.policy")
    if (
        isinstance(c["max_extra_alignments"], bool)
        or not isinstance(c["max_extra_alignments"], int)
        or c["max_extra_alignments"] < 1
    ):
        raise ValueError("Invalid max_extra_alignments")
    if (
        isinstance(c["mask_dedup_iou"], bool)
        or not isinstance(c["mask_dedup_iou"], (int, float))
        or not 0 < c["mask_dedup_iou"] <= 1
    ):
        raise ValueError("Invalid mask_dedup_iou")
    n = cfg["vlm"].get("max_workers", 1)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("vlm.max_workers must be a positive integer")
    c = cfg["completion_review"]
    if c.get("policy", "legacy") not in ("legacy", "reshape_gate"):
        raise ValueError("Invalid completion review policy")
    if not c["enabled"]:
        c["policy"] = "legacy"
    if c.get("policy") == "reshape_gate" and c["soft_retry"]:
        raise ValueError("reshape_gate requires soft_retry disabled")
    for key in ("enabled", "soft_retry"):
        if not isinstance(c[key], bool):
            raise ValueError("completion_review." + key + " must be boolean")
    for key in ("max_workers", "max_image_side"):
        if isinstance(c[key], bool) or not isinstance(c[key], int) or c[key] < 1:
            raise ValueError("completion_review." + key + " must be positive integer")
    import math

    n = cfg["vlm"]["retries"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("vlm.retries must be a positive integer")
    if (
        isinstance(c["context_padding"], bool)
        or not isinstance(c["context_padding"], (int, float))
        or not math.isfinite(c["context_padding"])
        or c["context_padding"] < 0
    ):
        raise ValueError("Invalid review context padding")
    timeout = cfg.get("runtime", {}).get("stage_timeout_s", 21600)
    if timeout is not None and (
        isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0
    ):
        raise ValueError("runtime.stage_timeout_s must be positive or null")
    if cfg["hoi_finalize"].get("output_frame", "hoi_aligned") not in ("wilor", "hoi_aligned"):
        raise ValueError("Invalid hoi_finalize.output_frame")
    return cfg


def worker_environment(gpu):
    env = os.environ.copy()
    dotenv = ROOT / ".env"
    if dotenv.exists():
        for line in dotenv.read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env.setdefault(key.strip(), value.strip())
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYOPENGL_PLATFORM="egl",
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="False",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
    )
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env
