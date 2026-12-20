from ...project_weights import MANIFEST, load_project
from .residual import ResidualGeometryField
from .graph import StructureField


def load_k(checkpoint, device="cuda"):
    state = load_project(checkpoint)
    config = MANIFEST["split"]
    model = StructureField(ResidualGeometryField(**config["geometry"]), config["structure"])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)
