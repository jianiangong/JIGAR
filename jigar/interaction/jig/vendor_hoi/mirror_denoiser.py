# Portions adapted from Tencent Hunyuan3D-2.1, hy3dshape/models/denoisers/hunyuandit.py.
# Copyright (C) 2024 Tencent. All rights reserved.
# The JIGAR authors modified the denoiser to support hand conditioning,
# attention biases and feed-forward adapters. See Notice, THIRD_PARTY.md
# and licenses/Hunyuan3D-2.1-LICENSE.txt for the applicable terms.

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn

from .mirror_constants import (
    CONTEXT_DIM,
    IMAGE_CONTEXT_LEN,
    K_LAT,
    LATENT_DIM,
)
from .lora import (
    LORA_RANK,
    LORA_TARGETS,
    attach_attention_lora,
    attach_lora,
    attach_moe_ffn_lora,
    translate_state_dict_for_lora,
)
from .union_adapter import UnionFFNResidualAdapter
from hy3dshape.models.denoisers.hunyuandit import HunYuanDiTPlain

MODALITY_EMBED_STD = 0.02


class FFNWithUnionAdapter(nn.Module):
    def __init__(self, base: nn.Module, width: int, bottleneck: int = 64):
        super().__init__()
        self.base = base
        self.adapter = UnionFFNResidualAdapter(width, bottleneck)

        self.base.requires_grad_(False)
        self.adapter.requires_grad_(False)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:

        return self.base(inp) + self.adapter(inp)


def attach_union_ffn_adapters(blocks: nn.ModuleList, *, width: int, bottleneck: int = 64) -> int:

    mounted = 0
    for index, block in enumerate(blocks):
        name = "moe" if block.use_moe else "mlp"
        base = getattr(block, name, None)
        if isinstance(base, FFNWithUnionAdapter):
            raise RuntimeError("The feed-forward block already has a union adapter")
        if not isinstance(base, nn.Module):
            raise RuntimeError("The base layer must be a torch module")
        setattr(block, name, FFNWithUnionAdapter(base, width, bottleneck))
        mounted += 1
    return mounted


class MirrorDenoiser(HunYuanDiTPlain):
    def __init__(
        self,
        *args,
        hand_tokens: int = K_LAT,
        reuse_x_embedder: bool = True,
        lora_rank: int = LORA_RANK,
        lora_targets: tuple[str, ...] = LORA_TARGETS,
        union_ffn_adapter: bool = True,
        union_ffn_bottleneck: int = 64,
        modality_embed_std: float = MODALITY_EMBED_STD,
        hand_logit_bias: bool = False,
        attn1_lora_rank: int = 0,
        unfreeze_union_adapter: bool = False,
        ffn_lora_rank: int = 0,
        ffn_lora_blocks: str = "last6",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.hand_tokens = int(hand_tokens)
        self.reuse_x_embedder = bool(reuse_x_embedder)
        self.union_ffn_adapter_enabled = bool(union_ffn_adapter)
        self.union_ffn_bottleneck = int(union_ffn_bottleneck)
        self.hand_logit_bias_enabled = bool(hand_logit_bias)
        self.attn1_lora_rank = int(attn1_lora_rank)
        self.unfreeze_union_adapter = bool(unfreeze_union_adapter)
        self.ffn_lora_rank = int(ffn_lora_rank)
        self.ffn_lora_blocks = str(ffn_lora_blocks)
        if self.union_ffn_bottleneck <= 0:
            raise ValueError("The union adapter bottleneck size must be positive")
        if int(lora_rank) <= 0:
            raise ValueError("LoRA rank must be positive")
        if self.attn1_lora_rank < 0 or self.ffn_lora_rank < 0:
            raise ValueError("Attention and FFN LoRA ranks must be nonnegative")
        if self.ffn_lora_blocks != "last6":
            raise ValueError("FFN LoRA supports only the last6 block selection")
        if self.unfreeze_union_adapter and not self.union_ffn_adapter_enabled:
            raise ValueError("Enable union_ffn_adapter before unfreezing it")

        self.union_ffn_mounts = 0
        if self.union_ffn_adapter_enabled:
            self.union_ffn_mounts = attach_union_ffn_adapters(
                self.blocks,
                width=self.hidden_size,
                bottleneck=self.union_ffn_bottleneck,
            )

        in_width = self.hidden_size if reuse_x_embedder else LATENT_DIM
        self.hand_act = nn.SiLU() if reuse_x_embedder else nn.Identity()
        self.hand_proj = nn.Linear(in_width, self.context_dim)
        self.hand_norm = nn.LayerNorm(self.context_dim)

        self.hand_modality_embedding = nn.Parameter(torch.randn(self.context_dim) * modality_embed_std)
        self.image_modality_embedding = nn.Parameter(torch.randn(self.context_dim) * modality_embed_std)

        self.hand_logit_bias = nn.Parameter(torch.zeros(self.depth))

        self.lora_mounts = attach_lora(self.blocks, rank=lora_rank, targets=lora_targets)
        self.attn1_lora_mounts = 0
        if self.attn1_lora_rank > 0:
            self.attn1_lora_mounts = attach_attention_lora(
                self.blocks,
                attention="attn1",
                rank=self.attn1_lora_rank,
                targets=lora_targets,
            )
        self.ffn_lora_mounts = 0
        if self.ffn_lora_rank > 0:
            self.ffn_lora_mounts = attach_moe_ffn_lora(
                self.blocks,
                rank=self.ffn_lora_rank,
                block_selection=self.ffn_lora_blocks,
            )
        self._zero_modality = False
        self.gradient_checkpointing = False

    def load_u0_mirror_checkpoint(self, checkpoint: dict) -> None:

        if checkpoint.get("format") != "hoi_mirror_u0_base_v1":
            raise RuntimeError("Expected a hoi_mirror_u0_base_v1 checkpoint")
        state = checkpoint.get("mirror_state_dict")
        if not isinstance(state, dict):
            raise RuntimeError("Expected a dictionary of mirror weights")

        state = translate_state_dict_for_lora(self, state)
        incompatible = self.load_state_dict(state, strict=False)
        allowed_missing = {
            name
            for name, _ in self.named_parameters()
            if name.startswith(("hand_proj.", "hand_norm."))
            or name
            in (
                "hand_modality_embedding",
                "image_modality_embedding",
                "hand_logit_bias",
            )
            or name.endswith(("lora_A", "lora_B"))
        }
        missing = set(incompatible.missing_keys)
        unexpected = set(incompatible.unexpected_keys)
        if missing != allowed_missing or unexpected:
            raise RuntimeError(
                "U0 mirror strict-load mismatch:"
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )

        for block in self.blocks:
            name = "moe" if block.use_moe else "mlp"
            wrapped = getattr(block, name)
            if not isinstance(wrapped, FFNWithUnionAdapter):
                raise RuntimeError("Expected an FFN layer wrapped in a union adapter")
            wrapped.adapter.requires_grad_(self.unfreeze_union_adapter)

    def embed_hand(self, hand_latent: torch.Tensor) -> torch.Tensor:

        if hand_latent.shape[-1] != LATENT_DIM:
            raise ValueError("Unexpected hand latent width")
        if hand_latent.shape[1] != self.hand_tokens:
            raise ValueError("Unexpected hand token count")
        h = hand_latent
        if self.reuse_x_embedder:
            h = self.x_embedder(h)
        h = self.hand_act(h)
        h = self.hand_norm(self.hand_proj(h))
        if not self._zero_modality:
            h = h + self.hand_modality_embedding.to(h.dtype)
        return h

    def build_context(
        self, image_context: torch.Tensor, hand_latent: torch.Tensor | None
    ) -> torch.Tensor:
        img = image_context
        if not self._zero_modality:
            img = img + self.image_modality_embedding.to(img.dtype)
        if hand_latent is None:
            return img
        return torch.cat([img, self.embed_hand(hand_latent)], dim=1)

    def forward(self, x, t, contexts, *, hand_latent=None, drop_hand=False, **kwargs):

        image_context = contexts["main"]
        if image_context.shape[1] != IMAGE_CONTEXT_LEN:
            raise ValueError("Unexpected image token count")
        if image_context.shape[-1] != CONTEXT_DIM:
            raise ValueError("Unexpected image context width")
        merged = dict(contexts)
        merged["main"] = self.build_context(image_context, None if drop_hand else hand_latent)
        use_hand_logit_bias = self.hand_logit_bias_enabled and not drop_hand and hand_latent is not None
        if not self.gradient_checkpointing or not self.training:
            if not use_hand_logit_bias:
                return super().forward(x, t, merged, **kwargs)
            return self._dit_forward_with_hand_logit_bias(x, t, merged, **kwargs)
        return self._checkpointed_dit_forward(
            x, t, merged, use_hand_logit_bias=use_hand_logit_bias, **kwargs
        )

    def _key_logit_bias(self, layer: int, cond: torch.Tensor) -> torch.Tensor:
        expected = IMAGE_CONTEXT_LEN + self.hand_tokens
        if cond.shape[1] != expected:
            raise ValueError("Unexpected combined context length")
        return torch.cat(
            [
                self.hand_logit_bias.new_zeros(IMAGE_CONTEXT_LEN),
                self.hand_logit_bias[layer].expand(self.hand_tokens),
            ]
        )

    def _dit_forward_with_hand_logit_bias(self, x, t, contexts, **kwargs):

        cond = contexts["main"]
        t = self.t_embedder(t, condition=kwargs.get("guidance_cond"))
        x = self.x_embedder(x)
        if self.use_pos_emb:
            x = x + self.pos_embed.to(x.dtype)
        if self.use_attention_pooling:
            extra_vec = self.pooler(cond, None)
            c = t + self.extra_embedder(extra_vec)
        else:
            c = t
        if self.with_decoupled_ca:
            additional_cond = self.additional_cond_proj(contexts["additional"])
            cond = torch.cat([cond, additional_cond], dim=1)
        x = torch.cat([c, x], dim=1)

        skips = []
        for layer, block in enumerate(self.blocks):
            skip = None if layer <= self.depth // 2 else skips.pop()
            x = block(
                x,
                c,
                cond,
                skip_value=skip,
                key_logit_bias=self._key_logit_bias(layer, cond),
            )
            if layer < self.depth // 2:
                skips.append(x)
        return self.final_layer(x)

    def _checkpointed_dit_forward(self, x, t, contexts, *, use_hand_logit_bias: bool = False, **kwargs):

        from torch.utils.checkpoint import checkpoint

        cond = contexts["main"]
        t = self.t_embedder(t, condition=kwargs.get("guidance_cond"))
        x = self.x_embedder(x)
        if self.use_pos_emb:
            x = x + self.pos_embed.to(x.dtype)
        if self.use_attention_pooling:
            extra_vec = self.pooler(cond, None)
            c = t + self.extra_embedder(extra_vec)
        else:
            c = t
        if self.with_decoupled_ca:
            additional_cond = self.additional_cond_proj(contexts["additional"])
            cond = torch.cat([cond, additional_cond], dim=1)
        x = torch.cat([c, x], dim=1)

        skips = []
        for layer, block in enumerate(self.blocks):
            skip = None if layer <= self.depth // 2 else skips.pop()
            if use_hand_logit_bias:
                bias = self._key_logit_bias(layer, cond)
                if skip is None:
                    x = checkpoint(
                        lambda hidden, time_cond, text, attention_bias, module=block: module(
                            hidden,
                            time_cond,
                            text,
                            skip_value=None,
                            key_logit_bias=attention_bias,
                        ),
                        x,
                        c,
                        cond,
                        bias,
                        use_reentrant=False,
                    )
                else:
                    x = checkpoint(
                        lambda hidden, time_cond, text, skip_value, attention_bias, module=block: module(
                            hidden,
                            time_cond,
                            text,
                            skip_value=skip_value,
                            key_logit_bias=attention_bias,
                        ),
                        x,
                        c,
                        cond,
                        skip,
                        bias,
                        use_reentrant=False,
                    )
            elif skip is None:
                x = checkpoint(
                    lambda hidden, time_cond, text, module=block: module(
                        hidden, time_cond, text, skip_value=None
                    ),
                    x,
                    c,
                    cond,
                    use_reentrant=False,
                )
            else:
                x = checkpoint(
                    lambda hidden, time_cond, text, skip_value, module=block: module(
                        hidden, time_cond, text, skip_value=skip_value
                    ),
                    x,
                    c,
                    cond,
                    skip,
                    use_reentrant=False,
                )
            if layer < self.depth // 2:
                skips.append(x)
        return self.final_layer(x)

    @contextmanager
    def zeroed_modality_embeddings(self):

        prev = self._zero_modality
        self._zero_modality = True
        try:
            yield
        finally:
            self._zero_modality = prev
