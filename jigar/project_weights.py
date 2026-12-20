"""Project-only release files and the locally assembled model."""

from pathlib import Path

from .pipeline.io import read_json, sha

MANIFEST_PATH = Path(__file__).with_name("weights.json")
MANIFEST = read_json(MANIFEST_PATH)
FILES = MANIFEST["files"]


def from_config(config_path, value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else (config_path.resolve().parent / path).resolve()


def cache_dir(config_path, machine):
    default = "../.jigar/models/u0-" + FILES["u0.safetensors"]["sha256"][:12]
    return from_config(config_path, machine.get("u0_cache", default))


def release_paths(config_path, machine):
    directory = from_config(config_path, machine["weights"])
    return (
        directory / "jig.safetensors",
        directory / "split.safetensors",
        cache_dir(config_path, machine) / "u0_local.safetensors",
    )


def verify_file(path, digest=sha):
    if not path.is_file():
        raise FileNotFoundError(f"Missing weight file {path}")
    if path.name not in FILES or digest(path) != FILES[path.name]["sha256"]:
        raise ValueError(f"Weight checksum mismatch for {path}")


def load_project(path):
    from safetensors.torch import load_file

    path = Path(path)
    verify_file(path)
    return load_file(path, device="cpu")


def cache_record(digest):
    return {
        "official_sha256": MANIFEST["official_sha256"],
        "update_sha256": FILES["u0.safetensors"]["sha256"],
        "merged_sha256": digest,
    }


def valid_cache(path, digest=sha):
    path = Path(path)
    receipt = path.with_name("receipt.json")
    if not path.is_file() or not receipt.is_file():
        return False
    try:
        return read_json(receipt) == cache_record(digest(path))
    except (ValueError, OSError):
        return False


def load_base(path):
    path = Path(path)
    from safetensors.torch import load_file

    return {"format": "hoi_mirror_u0_base_v1", "mirror_state_dict": load_file(path, device="cpu")}
