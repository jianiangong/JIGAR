"""Offline regression tests for the source installer and worker settings."""

import hashlib
import importlib.util
import io
import json
import sys
import tarfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from jigar.infer import settings
from jigar.pipeline.resources import model_paths
from jigar.vision.hand_pose.wilor import pose_crop_boxes

spec = importlib.util.spec_from_file_location(
    "jigar_install", Path(__file__).resolve().parents[1] / "install.py"
)
install = importlib.util.module_from_spec(spec)
spec.loader.exec_module(install)


class Setup(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "configs/local.json"
        self.config.parent.mkdir()
        template = (install.ROOT / "configs/machine.example.json").read_text()
        (self.config.parent / "machine.example.json").write_text(template)
        self.machine = json.loads(template)
        self.machine["hf_home"] = "../model cache"
        self.config.write_text(json.dumps(self.machine))
        env = self.root / ".venv"
        (env / "lib/python3.11/site-packages").mkdir(parents=True)
        override = patch.multiple(
            install, ROOT=self.root, CACHE=self.root / ".jigar", CONFIG=self.config, ENV=env
        )
        override.start()
        self.addCleanup(override.stop)

    def test_one_interpreter_and_shared_cache(self):
        cfg = settings(self.config)
        self.assertEqual(set(cfg["environments"].values()), {sys.executable})
        hub = self.root / "model cache/hub"
        for stage in ("segment_original", "segment_inpaint", "inpaint"):
            self.assertTrue(model_paths(stage, cfg)[0].is_relative_to(hub))
        self.assertEqual(Path(cfg["hoi_reconstruct"]["hf_home"]), hub.parent)
        self.assertEqual(Path(cfg["wilor"]["repo"]), self.root / "external/WiLoR")

    def test_previous_machine_paths(self):
        self.machine.update(python={"hoi": "hoi-python", "segment": "sam-python"}, flux_cache="../flux")
        self.config.write_text(json.dumps(self.machine))
        cfg = settings(self.config)
        self.assertEqual(cfg["environments"]["align"], "sam-python")
        self.assertEqual(cfg["environments"]["hoi_fit"], "hoi-python")
        self.assertEqual(cfg["environments"]["finalize"], sys.executable)
        self.assertIsNone(cfg["sam3_home"])
        self.assertEqual(Path(cfg["inpaint"]["hf_home"]), self.root / "flux/huggingface")

    def test_config_is_created_once(self):
        self.config.unlink()
        with redirect_stdout(io.StringIO()):
            install.configure()
            self.assertEqual(
                self.config.read_bytes(), (self.config.parent / "machine.example.json").read_bytes()
            )
            self.config.write_text('{"keep": true}')
            install.configure()
        self.assertEqual(json.loads(self.config.read_text()), {"keep": True})

    def test_source_cache_and_checksums(self):
        revision = "a" * 40
        archive = install.CACHE / "downloads" / (revision + ".tar.gz")
        archive.parent.mkdir(parents=True)
        spec = {"repo": "example/Model", "revision": revision, "sha256": "0" * 64}
        with patch("urllib.request.urlopen") as fetch, redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                install.install_source(spec, offline=True)
            with tarfile.open(archive, "w:gz") as tar:
                tar.addfile(tarfile.TarInfo("Model-rev/code.py"), io.BytesIO())
            with self.assertRaises(ValueError):
                install.install_source(spec, offline=True)
            spec["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
            install.install_source(spec, offline=True)
            local = self.root / "external/Model"
            self.assertTrue((local / "code.py").exists())
            (local / "user-file").write_text("keep")
            install.install_source(spec, offline=True)
            with self.assertRaises(RuntimeError):
                install.install_source(dict(spec, revision="b" * 40), offline=True)
            self.assertEqual((local / "user-file").read_text(), "keep")
            fetch.assert_not_called()

    def test_archive_cannot_escape_checkout(self):
        archive = self.root / "bad.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.addfile(tarfile.TarInfo("repo/../outside"), io.BytesIO())
        with self.assertRaises(ValueError):
            install.unpack(archive, self.root / "checkout")
        self.assertFalse((self.root / "outside").exists())

    def test_pose_corners_match_legacy_rounding(self):
        corners = np.array([[12.3, 16.9, 30.5, 31.5]], dtype=np.float32)
        np.testing.assert_array_equal(pose_crop_boxes(corners), [[12, 17, 30, 32]])
