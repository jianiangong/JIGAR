from __future__ import annotations

import math

import torch
import torch.nn as nn


class UnionFFNResidualAdapter(nn.Module):
    def __init__(self, width: int, bottleneck: int = 64):
        super().__init__()
        if width <= 0 or bottleneck <= 0:
            raise ValueError("adapter widths must be positive")
        self.width = int(width)
        self.bottleneck = int(bottleneck)
        self.down = nn.Linear(self.width, self.bottleneck)
        self.activation = nn.GELU()
        self.up = nn.Linear(self.bottleneck, self.width)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.detach_delta = False
        self.enabled = True

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return inputs.new_zeros(inputs.shape)
        output = self.up(self.activation(self.down(inputs)))
        return output.detach() if self.detach_delta else output
