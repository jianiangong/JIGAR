import contextlib
import io
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np

from jigar.infer import export_pair, main, settings, single_case
from jigar.pipeline.artifacts import STAGES
from jigar.pipeline.io import read_json, write_json, sha
from jigar.interaction.mano_tables import read_tables
from jigar.interaction.hand_mapping.rigid import FINGER_ROWS


class SingleImage(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.photo = self.root / "user photo.png"
        Image.new("RGB", (48, 48), "green").save(self.photo)
        self.config = Path(__file__).resolve().parents[1] / "configs/machine.example.json"

    def test_pipeline(self):
        cfg = settings(self.config)
        self.assertEqual(len(STAGES), 13)
        self.assertNotIn("reconstruct", STAGES)
        self.assertEqual(
            STAGES[-5:], ("hoi_reconstruct", "hoi_split", "hoi_fit", "hoi_reshape", "hoi_finalize")
        )
        self.assertEqual(cfg["hoi_fit"]["mode"], "rigid")
        self.assertEqual(
            cfg["hoi_reconstruct"]["mano_pkl"],
            str(Path(cfg["wilor"]["repo"]) / "mano_data/MANO_RIGHT.pkl"),
        )
        self.assertEqual(single_case(self.photo, cfg).id, "image")
        self.assertEqual(len(FINGER_ROWS), 5)

    def test_explicit_backend(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            main(["--image", str(self.photo), "--config", str(self.config)])
        self.assertEqual(exc.exception.code, 2)

    def test_no_upload_during_preflight(self):
        with (
            patch("jigar.infer.run") as invoke,
            patch("jigar.infer.doctor", return_value={"ok": True}),
            patch("jigar.infer.plan", return_value=[{}] * 13),
        ):
            self.assertEqual(
                main(
                    ["--image", str(self.photo), "--config", str(self.config), "--live-vlm", "--check"]
                ),
                0,
            )
            invoke.assert_not_called()

    def test_replay_fails_closed(self):
        replay = self.root / "r.json"
        write_json(replay, {"sample": {"image_sha256": "wrong"}})
        cfg = settings(self.config, replay)
        with self.assertRaisesRegex(ValueError, "No matching"):
            single_case(self.photo, cfg)
        write_json(replay, {"a": {}, "b": {}})
        with self.assertRaisesRegex(ValueError, "exactly one"):
            single_case(self.photo, cfg)

    def test_reject_directory(self):
        with self.assertRaises(ValueError):
            single_case(self.root, settings(self.config))

    def test_topology(self):
        p = self.root / "table.pkl"
        data = dict(
            f=np.zeros((1538, 3), np.int64), J_regressor=np.zeros((16, 778)), weights=np.ones((778, 16))
        )
        p.write_bytes(pickle.dumps(data, protocol=4))
        self.assertEqual(read_tables(p)["weights"].shape, (778, 16))
        data["f"][0, 0] = 778
        p.write_bytes(pickle.dumps(data, protocol=4))
        with self.assertRaises(ValueError):
            read_tables(p)

    def test_export(self):
        case = self.root / "case"
        final = case / "final"
        final.mkdir(parents=True)
        out = self.root / "result"
        meta = dict(
            output_frame="wilor",
            units="meters",
            axes={},
            object_source="split",
            files={},
            private_path=str(case),
        )
        hashes = {}
        for name in ("hand.ply", "object.ply"):
            (final / name).write_bytes(name.encode())
            hashes["final/" + name] = sha(final / name)
            meta["files"][name] = {"sha256": sha(final / name)}
        write_json(final / "metadata.json", meta)
        hashes["final/metadata.json"] = sha(final / "metadata.json")
        write_json(case / "status/hoi_finalize.json", dict(status="success", outputs=hashes))
        export_pair(case, out, "replay")
        self.assertEqual({p.name for p in out.iterdir()}, {"hand.ply", "object.ply", "metadata.json"})
        self.assertNotIn("private_path", read_json(out / "metadata.json"))
        with self.assertRaises(FileExistsError):
            export_pair(case, out, "replay")
        (final / "object.ply").write_bytes(b"stale")
        with self.assertRaises(ValueError):
            export_pair(case, self.root / "other", "replay")
