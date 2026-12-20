from __future__ import annotations
from collections.abc import Mapping
import torch
from torch import nn


def strict_load_trainable(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    live = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    state = dict(state)

    legacy = set(live) - set(state)
    if legacy == {"hand_logit_bias"} and "hand_logit_bias" in live:
        state["hand_logit_bias"] = torch.zeros_like(live["hand_logit_bias"])
    if set(state) != set(live):
        raise RuntimeError(
            f"Trainable checkpoint keys differ with missing keys {sorted(set(live) - set(state))[:8]} and extra keys {sorted(set(state) - set(live))[:8]}"
        )
    with torch.no_grad():
        for name, parameter in live.items():
            value = state[name]
            if tuple(value.shape) != tuple(parameter.shape):
                raise RuntimeError(
                    f"resume {name} shape={tuple(value.shape)} != {tuple(parameter.shape)}"
                )
            parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))

    if (
        hasattr(model, "hand_logit_bias_enabled")
        and not bool(model.hand_logit_bias_enabled)
        and "hand_logit_bias" in state
        and bool(torch.count_nonzero(state["hand_logit_bias"]).item())
    ):
        model.hand_logit_bias_enabled = True
