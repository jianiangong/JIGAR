from __future__ import annotations

from pathlib import Path

import numpy as np

from .vendor_hoi.hand_watertight import cap_mano_wrist


_MANO16_TO_OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
_TIP_VERTICES = (745, 317, 444, 556, 673)


class ManoTopology:
    def __init__(self, pkl_path: str | Path):
        from ..mano_tables import read_tables

        tables = read_tables(pkl_path)
        self.faces = tables["faces"]
        self.j_regressor = tables["regressor"]
        if self.faces.shape != (1538, 3) or self.j_regressor.shape != (16, 778):
            raise ValueError("Expected MANO topology with 1,538 faces and a 16 x 778 joint regressor")

    def joints21(self, vertices778: np.ndarray) -> np.ndarray:
        v = np.asarray(vertices778, dtype=np.float64)
        if v.shape != (778, 3):
            raise ValueError("Expected a 778 x 3 MANO vertex array")
        j16 = self.j_regressor @ v
        tips = v[list(_TIP_VERTICES)]
        j21 = np.concatenate([j16, tips], axis=0)[_MANO16_TO_OPENPOSE]
        return j21

    def capped(self, vertices778: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:

        v, f, mask, meta = cap_mano_wrist(np.asarray(vertices778, np.float64), self.faces)
        if v.shape != (779, 3) or f.shape != (1554, 3):
            raise RuntimeError("Unexpected MANO topology after closing the wrist")
        return v, f, mask, meta
