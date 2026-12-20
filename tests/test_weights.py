"""Test local assembly without upstream models, downloads or a GPU."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from jigar.pipeline.io import sha, write_json
from jigar.project_weights import FILES, MANIFEST, cache_dir, release_paths, valid_cache

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare", ROOT / "prepare_weights.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class Preparation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "configs/local.json"
        self.machine = {"hf_home": "../cache", "weights": "../project files"}
        write_json(self.config, self.machine)
        self.weights = self.root / "project files"
        self.weights.mkdir()
        self.original = self.root / "model.fp16.ckpt"

    def tiny_models(self):
        base, updates = {}, {}
        for i in range(21):
            for attn in ["attn1", "attn2"]:
                for proj in ["to_q", "to_k", "to_v", "out_proj"]:
                    key = f"blocks.{i}.{attn}.{proj}."
                    base[key + "weight"] = torch.ones((2, 3), dtype=torch.float16)
                    updates[key + "delta.lora_A"] = torch.tensor([[1.0, 2.0, 3.0]])
                    updates[key + "delta.lora_B"] = torch.tensor([[2.0], [-1.0]])
            for linear in ["up", "down"]:
                for part in ["weight", "bias"]:
                    updates[f"blocks.{i}.union_ffn_adapter.{linear}.{part}"] = torch.tensor([float(i)])
        for i in range(584):
            base[f"other.{i}"] = torch.tensor([i], dtype=torch.float16)
        return base, updates

    def stage(self):
        base, updates = self.tiny_models()
        torch.save({"model": base}, self.original)
        files = {}
        for name in FILES:
            path = self.weights / name
            save_file(updates if name == "u0.safetensors" else {"toy": torch.eye(2)}, path)
            files[name] = {"sha256": sha(path)}
        for mapping, patch_values in [
            (FILES, files),
            (MANIFEST, {"official_sha256": sha(self.original)}),
        ]:
            override = patch.dict(mapping, patch_values)
            override.start()
            self.addCleanup(override.stop)

    def run_prepare(self, **kwargs):
        return prepare.prepare(self.config, self.machine, self.weights, **kwargs)

    def test_public_manifest(self):
        sums = (ROOT / "docs/weights.sha256").read_text().splitlines()
        self.assertEqual(
            {line.split()[1]: line.split()[0] for line in sums},
            {name: row["sha256"] for name, row in FILES.items()},
        )
        self.assertEqual(sum(f["tensors"] for f in FILES.values()), 1108)
        self.assertEqual(MANIFEST, json.loads((ROOT / "jigar/weights.json").read_text()))
        _, _, target = release_paths(self.config, self.machine)
        self.assertTrue(target.is_relative_to(self.root / ".jigar/models"))

    def test_official_resolution(self):
        repo = self.root / "cache/hub/models--tencent--Hunyuan3D-2.1"
        source = repo / "snapshots/a1" / prepare.DIT
        source.parent.mkdir(parents=True)
        source.touch()
        (repo / "refs").mkdir()
        (repo / "refs/main").write_text("a1\n")
        self.assertEqual(prepare.official_path(self.config, self.machine, None), source)
        self.machine["official_dit"] = "../another.ckpt"
        self.assertEqual(
            prepare.official_path(self.config, self.machine, None), self.root / "another.ckpt"
        )
        self.assertEqual(prepare.official_path(self.config, self.machine, self.original), self.original)
        del self.machine["official_dit"]
        source.unlink()
        with patch.dict(os.environ, {"HY3DGEN_MODELS": str(self.root)}):
            local = self.root / prepare.REPO / prepare.DIT
            local.parent.mkdir(parents=True)
            local.touch()
            self.assertEqual(prepare.official_path(self.config, self.machine, None), local)

    def test_rounding_and_mapping(self):
        weight = torch.ones((1, 1), dtype=torch.float16)
        a = torch.tensor([[0.0001]], dtype=torch.float16)
        result = prepare.apply_lora(weight, a, weight)
        self.assertEqual(result.dtype, torch.float32)
        self.assertGreater(result.item(), 1)
        with self.assertRaises(ValueError):
            prepare.apply_lora(weight, torch.ones(2, 2), weight)
        self.assertEqual(prepare.base_key("blocks.17.moe.x"), "blocks.17.moe.base.x")
        self.assertEqual(prepare.base_key("blocks.2.mlp.x"), "blocks.2.mlp.base.x")

    def test_unexpected_update(self):
        base, updates = self.tiny_models()
        updates["unrelated"] = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "inventory"):
            prepare.assemble(base, updates)

    def test_local_build_and_cache(self):
        self.stage()
        with self.assertRaisesRegex(FileNotFoundError, "Missing cache"):
            self.run_prepare(check=True)
        path = self.run_prepare(official=self.original)
        self.assertEqual(path, release_paths(self.config, self.machine)[2])
        self.assertFalse(path.is_relative_to(self.weights))
        actual = load_file(path)
        self.assertEqual(len(actual), 836)
        expected = torch.tensor([[3.0, 5.0, 7.0], [0.0, -1.0, -2.0]])
        self.assertTrue(torch.equal(actual["blocks.1.attn2.to_q.base.weight"], expected))
        self.assertTrue(torch.equal(actual["blocks.1.attn1.to_k.weight"], expected))
        self.assertEqual(actual["blocks.14.mlp.adapter.up.weight"].item(), 14.0)
        self.assertEqual(actual["blocks.15.moe.adapter.down.bias"].item(), 15.0)
        self.assertEqual(actual["other.33"].dtype, torch.float32)
        self.original.unlink()
        with patch("torch.load", side_effect=AssertionError("rebuilding a valid cache")):
            self.assertEqual(self.run_prepare(), path)
            self.assertEqual(self.run_prepare(check=True), path)
        with path.open("ab") as file:
            file.write(b"corruption")
        self.assertFalse(valid_cache(path))
        with self.assertRaisesRegex(ValueError, "Invalid cache"):
            self.run_prepare()

    def test_bad_input_is_rejected_before_loading(self):
        self.stage()
        with patch("torch.load", side_effect=AssertionError("unverified checkpoint loaded")):
            self.original.write_bytes(b"wrong checkpoint")
            with self.assertRaisesRegex(ValueError, "Unexpected official"):
                self.run_prepare(official=self.original)
            (self.weights / "jig.safetensors").write_bytes(b"bad file")
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.run_prepare()
            (self.weights / "jig.safetensors").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "jig.safetensors"):
                self.run_prepare()
        self.assertFalse(cache_dir(self.config, self.machine).exists())

    def test_keep_output_separate_and_atomic(self):
        self.stage()
        self.machine["u0_cache"] = self.machine["weights"] + "/local"
        with self.assertRaisesRegex(ValueError, "outside"):
            self.run_prepare(official=self.original)
        self.machine["u0_cache"] = "../local"
        with patch("safetensors.torch.save_file", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.run_prepare(official=self.original)
        self.assertFalse(cache_dir(self.config, self.machine).exists())

    def test_split_metadata_tracks_project_file(self):
        import numpy as np
        from jigar.interaction.hoi_split.engine import split_file

        class FixedPrediction:
            profile = {"model": "test"}

            def prepare(self, vertices, faces, case_id):
                return {"center": np.zeros(3), "scale": 1.0}

            def predict(self, prepared, vertices):
                return np.array([0.4, -0.4, -0.4]), np.zeros((4, 3)), {}

        source = self.root / "example.npz"
        np.savez(source, V=np.eye(3), F=np.array([[0, 1, 2]]))
        report = split_file(FixedPrediction(), source, self.root / "meshes", case_id="example")
        self.assertEqual(report["checkpoint_sha256"], FILES["split.safetensors"]["sha256"])
        self.assertEqual(report["empty_classes"], [])
