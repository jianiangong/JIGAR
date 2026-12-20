from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_RANK = 64
LORA_TARGETS = ("to_q", "to_k", "to_v", "out_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = LORA_RANK):
        super().__init__()
        if int(rank) <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.base.requires_grad_(False)
        self.rank = int(rank)
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta

    def extra_repr(self) -> str:
        return f"rank={self.rank}, in={self.in_features}, out={self.out_features}"


def attach_lora(blocks, *, rank: int = LORA_RANK, targets: tuple[str, ...] = LORA_TARGETS) -> int:

    mounted = 0
    for block in blocks:
        attn = block.attn2
        for name in targets:
            sub = getattr(attn, name, None)
            if isinstance(sub, nn.Linear):
                setattr(attn, name, LoRALinear(sub, rank=rank))
                mounted += 1
            elif isinstance(sub, LoRALinear):
                raise RuntimeError(f"attn2.{name} already has a LoRA adapter")
            else:
                raise RuntimeError(f"Expected a linear layer at attn2.{name}, got {type(sub)}")
    return mounted


def attach_attention_lora(
    blocks, *, attention: str, rank: int, targets: tuple[str, ...] = LORA_TARGETS
) -> int:

    if rank <= 0:
        raise ValueError("LoRA rank must be positive")
    if attention not in {"attn1", "attn2"}:
        raise ValueError("Choose attn1 or attn2 for attention")
    mounted = 0
    for index, block in enumerate(blocks):
        attn = getattr(block, attention, None)
        if not isinstance(attn, nn.Module):
            raise RuntimeError(f"Expected a module at blocks.{index}.{attention}")
        for name in targets:
            sub = getattr(attn, name, None)
            if isinstance(sub, nn.Linear):
                setattr(attn, name, LoRALinear(sub, rank=rank))
                mounted += 1
            elif isinstance(sub, LoRALinear):
                raise RuntimeError(f"blocks.{index}.{attention}.{name} already has a LoRA adapter")
            else:
                raise RuntimeError(
                    f"Expected a linear layer at blocks.{index}.{attention}.{name}, got {type(sub)}"
                )
    return mounted


def _attach_all_linear_children(module: nn.Module, *, rank: int, prefix: str) -> int:

    mounted = 0
    for name, child in list(module.named_children()):
        qualified = f"{prefix}.{name}" if prefix else name
        if isinstance(child, LoRALinear):
            raise RuntimeError(f"{qualified} already has a LoRA adapter")
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank))
            mounted += 1
        else:
            mounted += _attach_all_linear_children(child, rank=rank, prefix=qualified)
    return mounted


def attach_moe_ffn_lora(blocks, *, rank: int, block_selection: str = "last6") -> int:

    if rank <= 0:
        raise ValueError("FFN LoRA rank must be positive")
    if block_selection != "last6":
        raise ValueError("FFN LoRA supports only the last6 block selection")
    if len(blocks) < 6:
        raise ValueError("The model requires at least six blocks")
    selected = list(enumerate(blocks))[-6:]
    if not all(bool(getattr(block, "use_moe", False)) for _, block in selected):
        bad = [index for index, block in selected if not bool(getattr(block, "use_moe", False))]
        raise RuntimeError("All six selected blocks must use mixture-of-experts layers")

    mounted = 0
    for index, block in selected:
        wrapped = getattr(block, "moe", None)
        if not isinstance(wrapped, nn.Module):
            raise RuntimeError("Expected an FFN module")

        moe = getattr(wrapped, "base", wrapped)
        experts = getattr(moe, "experts", None)
        shared = getattr(moe, "shared_experts", None)
        if not isinstance(experts, nn.ModuleList) or not isinstance(shared, nn.Module):
            raise RuntimeError("Expected an expert module list and a shared module")
        feed_forwards = [*experts, shared]
        before = mounted
        for expert_index, feed_forward in enumerate(feed_forwards):
            label = "shared_experts" if expert_index == len(experts) else f"experts.{expert_index}"
            mounted += _attach_all_linear_children(
                feed_forward,
                rank=rank,
                prefix=f"blocks.{index}.moe.{label}",
            )
        if mounted == before:
            raise RuntimeError("No FFN linear layers were available for LoRA adapters")
    return mounted


def state_dict_without_lora(model: nn.Module) -> dict[str, Any]:

    remap: dict[str, str] = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        for key in module.base.state_dict():
            remap[f"{module_name}.base.{key}"] = f"{module_name}.{key}"
    output: dict[str, Any] = {}
    for name, value in model.state_dict().items():
        if name.endswith(("lora_A", "lora_B")):
            continue
        output[remap.get(name, name)] = value
    return output


def translate_state_dict_for_lora(model: nn.Module, state: Mapping[str, Any]) -> dict[str, Any]:

    translated = dict(state)
    for module_name, module in model.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        for key in module.base.state_dict():
            bare = f"{module_name}.{key}"
            wrapped = f"{module_name}.base.{key}"
            if wrapped in translated and bare in translated:
                raise RuntimeError(f"The checkpoint includes conflicting base keys {bare} and {wrapped}")
            if wrapped not in translated and bare in translated:
                translated[wrapped] = translated.pop(bare)
    return translated


def lora_is_identity(model) -> bool:

    for module in model.modules():
        if isinstance(module, LoRALinear) and module.lora_B.abs().max().item() != 0.0:
            return False
    return True
