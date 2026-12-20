"""Build the local DiT from the official checkpoint and the original U0 low-rank updates."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
import tempfile

from jigar.pipeline.io import read_json, sha, write_json
from jigar.pipeline.resources import hf_snapshot
from jigar.project_weights import (
    FILES,
    MANIFEST,
    cache_dir,
    cache_record,
    from_config,
    valid_cache,
    verify_file,
)

DIT = Path("hunyuan3d-dit-v2-1/model.fp16.ckpt")
REPO = "tencent/Hunyuan3D-2.1"
PROJECTION = re.compile(r"blocks\.\d+\.attn[12]\.(?:to_[qkv]|out_proj)\.weight")


def official_path(config, machine, override):
    if override is not None:
        return override.expanduser().resolve()
    if machine.get("official_dit"):
        return from_config(config, machine["official_dit"])
    hub = from_config(config, machine["hf_home"]) / "hub"
    local = Path(os.environ.get("HY3DGEN_MODELS", "~/.cache/hy3dgen")).expanduser()
    for candidate in (hf_snapshot(REPO, {}, hub) / DIT, local / REPO / DIT):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing {DIT}. Pass --official with the authorized local DiT checkpoint.")


def base_key(key):
    key = re.sub(r"^(blocks\.\d+\.attn2\.(?:to_[qkv]|out_proj))\.", r"\1.base.", key)
    return re.sub(r"^(blocks\.\d+\.(?:mlp|moe))\.", r"\1.base.", key)


def apply_lora(weight, a, b):
    if (
        a.ndim != 2
        or b.ndim != 2
        or b.shape[1] != a.shape[0]
        or weight.shape != (b.shape[0], a.shape[1])
    ):
        raise ValueError("The low-rank factors do not match the projection")
    # Training used alpha equal to rank. Promote before multiplying and adding.
    return weight.float() + b.float() @ a.float()


def assemble(base, updates):
    result = {}
    remaining = dict(updates)
    projections = 0
    for name, weight in base.items():
        value = weight.float()
        if PROJECTION.fullmatch(name):
            prefix = name.removesuffix(".weight") + ".delta."
            value = apply_lora(
                weight, remaining.pop(prefix + "lora_A"), remaining.pop(prefix + "lora_B")
            )
            projections += 1
        result[base_key(name)] = value
    for layer in range(21):
        branch = "mlp" if layer < 15 else "moe"
        for linear in ("down", "up"):
            for part in ("weight", "bias"):
                suffix = f"{linear}.{part}"
                name = f"blocks.{layer}.union_ffn_adapter.{suffix}"
                result[f"blocks.{layer}.{branch}.adapter.{suffix}"] = remaining.pop(name)
    if remaining or len(base) != 752 or projections != 168 or len(result) != 836:
        raise ValueError("Unexpected DiT or U0 tensor inventory")
    return result


def prepare(config, machine, weights, official=None, check=False):
    for name in FILES:
        verify_file(weights / name)
    directory = cache_dir(config, machine).resolve()
    target = directory / "u0_local.safetensors"
    if directory.is_relative_to(weights.resolve()):
        raise ValueError("Choose a u0_cache directory outside the project weight folder.")
    cached = directory.exists()
    if cached:
        if not valid_cache(target):
            raise ValueError(f"Invalid cache at {directory}. Move it aside before rebuilding.")
        if official is None:
            return target
    elif check:
        raise FileNotFoundError(f"Missing cache at {directory}. Run prepare_weights.py first.")

    source = official_path(config, machine, official)
    if sha(source) != MANIFEST["official_sha256"]:
        raise ValueError(f"Unexpected official checkpoint. Expected {DIT}")
    if cached:
        return target
    import torch
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(min(torch.get_num_threads(), 8))
    base = torch.load(source, weights_only=True, map_location="cpu", mmap=True)["model"]
    updates = load_file(weights / "u0.safetensors", device="cpu")
    state = assemble(base, updates)
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Publish the verified file and receipt together, outside the distributable weight folder.
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staged = Path(tmp) / "model"
        staged.mkdir()
        file = staged / target.name
        save_file(state, file)
        write_json(staged / "receipt.json", cache_record(sha(file)))
        staged.rename(directory)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.json"))
    parser.add_argument("--official", type=Path, help="Override the cached official DiT checkpoint")
    parser.add_argument("--weights", type=Path, help="Directory with the three project files")
    parser.add_argument(
        "--check", action="store_true", help="Only verify project files and the local model"
    )
    args = parser.parse_args(argv)
    try:
        config = args.config.expanduser()
        if not config.is_file():
            raise FileNotFoundError(f"Missing {config}. Run install.py or supply --config.")
        machine = read_json(config)
        weights = args.weights.expanduser() if args.weights else from_config(config, machine["weights"])
        result = prepare(config, machine, weights, args.official, args.check)
        print(f"Verified three project files. Local model ready at {result}")
    except (OSError, RuntimeError, KeyError, ValueError, ImportError) as exc:
        print(f"Could not prepare weights. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
