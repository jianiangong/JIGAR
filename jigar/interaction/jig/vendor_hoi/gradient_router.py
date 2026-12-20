from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch.nn as nn

BUDGET_BUCKETS = (
    "lora",
    "render_proj",
    "modality_embed",
    "capacity_attn1_lora",
    "capacity_union_adapter",
    "capacity_ffn_lora",
)
TRAINABLE_SUFFIXES = ("lora_A", "lora_B")
TRAINABLE_PREFIXES = ("render_proj.", "modality_embeddings.")


def _bucket(model: nn.Module, name: str) -> str | None:
    if name.endswith(TRAINABLE_SUFFIXES):
        if ".attn2." in name:
            return "lora"
        if ".attn1." in name:
            return "capacity_attn1_lora" if int(model.attn1_lora_rank) > 0 else None
        return "capacity_ffn_lora" if int(model.ffn_lora_rank) > 0 else None
    if name.startswith("modality_embeddings."):
        return "modality_embed"
    if name.startswith("render_proj."):
        return "render_proj" if bool(model.render_proj_enabled) else None
    if ".adapter." in name and bool(model.unfreeze_union_adapter):
        return "capacity_union_adapter"

    return None


def parameter_buckets(model: nn.Module) -> dict[str, str]:
    required = (
        "attn1_lora_rank",
        "unfreeze_union_adapter",
        "ffn_lora_rank",
        "ffn_lora_blocks",
        "render_proj_enabled",
    )
    missing = [n for n in required if not hasattr(model, n)]
    if missing:
        raise TypeError(f"Model attributes missing from the gradient router include {missing}")
    result = {
        name: bucket
        for name, _ in model.named_parameters()
        if (bucket := _bucket(model, name)) is not None
    }
    by_bucket = {b: [] for b in BUDGET_BUCKETS}
    for name, bucket in result.items():
        by_bucket[bucket].append(name)
    always = ["lora", "modality_embed"]
    if bool(model.render_proj_enabled):
        always.append("render_proj")
    absent = [b for b in always if not by_bucket[b]]
    if absent:
        raise RuntimeError(f"Required parameter groups are empty {absent}")
    enabled = {
        "capacity_attn1_lora": int(model.attn1_lora_rank) > 0,
        "capacity_union_adapter": bool(model.unfreeze_union_adapter),
        "capacity_ffn_lora": int(model.ffn_lora_rank) > 0,
        "render_proj": bool(model.render_proj_enabled),
    }
    bad = [b for b, on in enabled.items() if bool(by_bucket[b]) != on]
    if bad:
        raise RuntimeError(f"Parameter groups disagree with enabled adapters {bad}")
    return result


def calculated_budget(model: nn.Module) -> dict[str, Any]:
    buckets = parameter_buckets(model)
    params = dict(model.named_parameters())
    names = {b: [] for b in BUDGET_BUCKETS}
    counts = {b: 0 for b in BUDGET_BUCKETS}
    tensors = {b: 0 for b in BUDGET_BUCKETS}
    for name, bucket in buckets.items():
        names[bucket].append(name)
        counts[bucket] += params[name].numel()
        tensors[bucket] += 1
    for values in names.values():
        values.sort()
    return {
        "counts": counts,
        "tensor_counts": tensors,
        "names": names,
        "total": sum(counts.values()),
        "name_to_bucket": buckets,
    }


def route_gradients(model: nn.Module) -> dict[str, int]:

    spec = calculated_budget(model)
    selected = set(spec["name_to_bucket"])
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in selected)
    return dict(spec["counts"])


def assert_budget(
    model: nn.Module, counts: Mapping[str, int] | None = None, *, strict: bool = True
) -> dict[str, Any]:
    spec = calculated_budget(model)
    expected = spec["counts"]
    actual = (
        dict(counts)
        if counts is not None
        else {
            b: sum(
                p.numel()
                for n, p in model.named_parameters()
                if p.requires_grad and spec["name_to_bucket"].get(n) == b
            )
            for b in BUDGET_BUCKETS
        }
    )
    live = {n for n, p in model.named_parameters() if p.requires_grad}
    want = set(spec["name_to_bucket"])
    problems = []
    if set(actual) != set(BUDGET_BUCKETS):
        problems.append(f"Unexpected parameter groups {sorted(actual)}")
    for b in BUDGET_BUCKETS:
        if int(actual.get(b, -1)) != int(expected[b]):
            problems.append(
                f"In group {b}, expected {expected[b]:,} parameters and found {actual.get(b, -1):,}"
            )
    missing, extra = want - live, live - want
    if missing or extra:
        problems.append(
            f"Trainable parameters differ with missing keys {sorted(missing)[:8]} and extra keys {sorted(extra)[:8]}"
        )
    live_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if live_total != spec["total"]:
        problems.append(
            f"The number of trainable parameters {live_total:,} differs from the expected {spec['total']:,}"
        )
    report = {
        "counts": dict(expected),
        "tensor_counts": dict(spec["tensor_counts"]),
        "names": dict(spec["names"]),
        "total": int(spec["total"]),
        "live_total": int(live_total),
        "exact_name_set_match": not missing and not extra,
        "problems": problems,
    }
    if problems and strict:
        raise RuntimeError("Trainable parameter checks failed. " + "\n  ".join(problems))
    return report


def format_budget(report: Mapping[str, Any]) -> str:
    lines = ["Trainable parameter counts by group"]
    for b in BUDGET_BUCKETS:
        lines.append(
            f"  {b:26s} {int(report['counts'][b]):>12,}  ({int(report['tensor_counts'][b])} tensors)"
        )
    lines.append(f"  {'TOTAL':26s} {int(report['total']):>12,}")
    return "\n".join(lines)


def frozen_sanity(model: nn.Module) -> list[str]:
    allowed = set(parameter_buckets(model))
    must_freeze = (
        "x_embedder",
        ".attn1.",
        ".mlp.",
        ".moe",
        "final_layer",
        "t_embedder",
        "default_modulation",
    )
    return [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and any(m in n for m in must_freeze) and n not in allowed
    ]


def trainable_groups(model: nn.Module, expected_total: int):

    groups = {"lora": [], "new_modules": [], "capacity": []}
    names = {k: [] for k in groups}
    seen = set()
    buckets = parameter_buckets(model)
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        bucket = buckets.get(name)
        if bucket is None:
            raise RuntimeError(f"Cannot assign {name} to a learning rate group")
        group = (
            "capacity"
            if bucket.startswith("capacity_")
            else ("lora" if bucket == "lora" else "new_modules")
        )
        if id(parameter) in seen:
            raise RuntimeError(f"Parameter {name} belongs to multiple groups")
        seen.add(id(parameter))
        groups[group].append(parameter)
        names[group].append(name)
    counts = {k: sum(p.numel() for p in v) for k, v in groups.items()}
    total = sum(counts.values())
    if total != expected_total:
        raise RuntimeError(
            f"The learning rate groups contain {total:,} parameters, expected {expected_total:,}"
        )
    return groups, counts


def make_optimizer(model: nn.Module, config, expected_total: int):

    import torch
    from train_config import require

    groups, counts = trainable_groups(model, expected_total)
    parameter_groups = [
        {
            "params": groups[name],
            "group_name": name,
            "lr": float(require(config, f"optimizer.lr_groups.{name}")),
            "initial_lr": float(require(config, f"optimizer.lr_groups.{name}")),
        }
        for name in ("lora", "new_modules", "capacity")
    ]
    optimizer = torch.optim.AdamW(
        parameter_groups,
        betas=tuple(float(v) for v in require(config, "optimizer.betas")),
        eps=float(require(config, "optimizer.eps")),
        weight_decay=float(require(config, "optimizer.weight_decay")),
    )
    return optimizer, groups, counts
