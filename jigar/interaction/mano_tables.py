"""Read only the topology, joint weights and skinning weights for rigid inference."""

import pickle
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix


class _UnusedParameter:
    """Placeholder for unused Chumpy parameters in the original MANO distribution."""


class _ManoReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("chumpy.ch", "Ch"), ("chumpy.reordering", "Select")}:
            return _UnusedParameter
        if module in ("scipy.sparse.csc", "scipy.sparse._csc") and name == "csc_matrix":
            return csc_matrix
        if (module, name) in {
            ("numpy", "dtype"),
            ("numpy", "ndarray"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"),
            ("__builtin__", "set"),
            ("builtins", "set"),
        }:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected class in MANO model {module}.{name}")


def read_tables(path):
    """Use the same trusted MANO_RIGHT.pkl as WiLoR. No second pickle is written."""
    with Path(path).open("rb") as stream:
        data = _ManoReader(stream, encoding="latin1").load()
    J = data["J_regressor"]
    tables = dict(
        faces=np.asarray(data["f"], dtype=np.int64),
        regressor=np.asarray(J.toarray() if hasattr(J, "toarray") else J, dtype=np.float64),
        weights=np.asarray(data["weights"], dtype=np.float64),
    )
    for key, shape in {"faces": (1538, 3), "regressor": (16, 778), "weights": (778, 16)}.items():
        if tables[key].shape != shape or not np.all(np.isfinite(tables[key])):
            raise ValueError(f"Invalid MANO {key}. Expected a finite array of shape {shape}")
    if tables["faces"].min() < 0 or tables["faces"].max() >= 778:
        raise ValueError("MANO topology contains an out-of-range vertex index")
    return tables
