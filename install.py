"""Install and check JIGAR in an active Python 3.11 Conda environment."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".jigar"
CONFIG = ROOT / "configs/local.json"
WHEEL_PAGES = (
    "https://download.pytorch.org/whl/cu128/torch/",
    "https://download.pytorch.org/whl/cu128/torchvision/",
    "https://data.pyg.org/whl/torch-2.11.0+cu128.html",
)


def run(*cmd):
    subprocess.run([str(part) for part in cmd], cwd=ROOT, check=True)


def check_environment():
    prefix = os.environ.get("CONDA_PREFIX")
    if (
        not prefix
        or os.environ.get("CONDA_DEFAULT_ENV") == "base"
        or Path(prefix).resolve() != Path(sys.prefix).resolve()
        or not (Path(prefix) / "conda-meta").is_dir()
        or sys.version_info[:2] != (3, 11)
    ):
        raise RuntimeError(
            "Use Python 3.11 from a dedicated Conda environment. "
            "Run 'conda create -n jigar python=3.11 pip -y' once, then "
            "'conda activate jigar' and 'python install.py'."
        )


def install_packages(offline):
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    options = ["--no-user", "--only-binary=torch,torchvision,torch-scatter,torch-cluster"]
    if offline:
        # Ignore any remote find-links configured for the user's normal pip runs.
        os.environ["PIP_CONFIG_FILE"] = os.devnull
        options.extend(["--no-index", "--find-links", CACHE / "wheels"])
        pip.append("--isolated")
    else:
        for page in WHEEL_PAGES:
            options.extend(["--find-links", page])
    run(*pip, "install", *options, "-r", "requirements.lock")
    run(*pip, "check")


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Source checksum mismatch for {path}. Check the download and revision.")


def unpack(archive, destination):
    # Copy regular files only. Never follow repository symlinks or restore file permissions.
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or len(name.parts) < 2:
                raise ValueError(f"Unsafe archive member {name}")
            if "__pycache__" in name.parts or name.suffix == ".pyc":
                continue
            path = destination.joinpath(*name.parts[1:])
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)


def install_source(spec, offline):
    repo, revision = spec["repo"], spec["revision"]
    destination = ROOT / "external" / repo.split("/")[1]
    marker = destination / ".jigar-revision"
    if marker.is_file() and marker.read_text().strip() == revision:
        return
    if destination.exists():
        raise RuntimeError(
            f"Preserving existing {destination}. Move it aside before installing {revision}."
        )
    archive = CACHE / "downloads" / (revision + ".tar.gz")
    archive.parent.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {repo} at {revision[:12]}", flush=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        if not archive.exists():
            if offline:
                raise FileNotFoundError(f"Offline source archive missing at {archive}")
            url = f"https://codeload.github.com/{repo}/tar.gz/{revision}"
            part = Path(temp) / "download"
            with urllib.request.urlopen(url, timeout=120) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            verify(part, spec["sha256"])
            part.replace(archive)
        else:
            verify(archive, spec["sha256"])
        source = Path(temp) / "source"
        unpack(archive, source)
        (source / marker.name).write_text(revision + "\n")
        source.rename(destination)


def configure():
    # SAM 3 resolves its tokenizer relative to its source tree.
    site = Path(sysconfig.get_path("purelib"))
    names = ["sam3", "chumpy", "diffusers/src"]
    paths = [os.path.relpath(ROOT / "external" / name, site) for name in names]
    (site / "jigar-sources.pth").write_text("\n".join(paths) + "\n")
    if not CONFIG.exists():
        shutil.copyfile(ROOT / "configs/machine.example.json", CONFIG)
        print("Created configs/local.json", flush=True)
    else:
        print("Kept configs/local.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Use .jigar/wheels and cached source archives only"
    )
    parser.add_argument("--check", action="store_true", help="Only test an existing installation")
    parser.add_argument("--gpu", type=int, help="Also test CUDA kernels on this GPU")
    args = parser.parse_args()
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("The pinned wheels require Linux x86-64.")
    check_environment()
    for key in ("PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_PYTHON"):
        os.environ.pop(key, None)
    os.environ["PYTHONNOUSERSITE"] = "1"
    if not args.check:
        install_packages(args.offline)
        for spec in json.loads((ROOT / "install/sources.json").read_text()):
            install_source(spec, args.offline)
        configure()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run(sys.executable, "-m", "jigar.check_env", *(["--cuda"] if args.gpu is not None else []))


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        RuntimeError,
        tarfile.TarError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"JIGAR installation check failed. {exc}")
