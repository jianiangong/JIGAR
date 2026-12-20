# Portions adapted from Tencent Hunyuan3D-2.1, hy3dshape/models/denoisers/hunyuandit.py.
# Copyright (C) 2024 Tencent. All rights reserved.
# The JIGAR authors modified the denoiser to combine image and hand-render
# tokens and apply low-rank updates. See Notice, THIRD_PARTY.md and
# licenses/Hunyuan3D-2.1-LICENSE.txt for the applicable terms.

from __future__ import annotations

import inspect
from contextlib import contextmanager

import torch
import torch.nn as nn

from .render_constants import (
    CONTEXT_DIM,
    IMAGE_CONTEXT_LEN,
    MODALITIES,
    RENDER_TOKENS,
    STREAMS_ROUND1,
)
from .mirror_denoiser import attach_union_ffn_adapters, FFNWithUnionAdapter
from .lora import (
    LORA_RANK,
    LORA_TARGETS,
    attach_attention_lora,
    attach_lora,
    attach_moe_ffn_lora,
    translate_state_dict_for_lora,
)
from hy3dshape.models.denoisers.hunyuandit import HunYuanDiTPlain


SLOT_STATES = ("both_present", "drop_partner", "drop_image", "drop_both")


class RenderDenoiser(HunYuanDiTPlain):
    def __init__(
        self,
        *args,
        render_tokens: int = RENDER_TOKENS,
        streams: tuple[str, ...] = STREAMS_ROUND1,
        render_proj: bool = True,
        cross_stream_proj: bool = False,
        partner_dropout: float = 0.0,
        image_slot_proj: bool = False,
        render_proj_hidden: int = 0,
        slot_dropout: dict | None = None,
        lora_rank: int = LORA_RANK,
        lora_targets: tuple[str, ...] = LORA_TARGETS,
        union_ffn_adapter: bool = True,
        union_ffn_bottleneck: int = 64,
        attn1_lora_rank: int = 0,
        unfreeze_union_adapter: bool = False,
        ffn_lora_rank: int = 0,
        ffn_lora_blocks: str = "last6",
        **kwargs,
    ):

        _base_params = set(inspect.signature(HunYuanDiTPlain.__init__).parameters) - {"self", "kwargs"}
        _unknown = sorted(set(kwargs) - _base_params)
        if _unknown:
            raise TypeError(f"Unsupported RenderDenoiser options {_unknown}")
        super().__init__(*args, **kwargs)
        self.render_tokens = int(render_tokens)
        self.streams = tuple(streams)
        self.render_proj_enabled = bool(render_proj)

        self.cross_stream_proj = bool(cross_stream_proj)
        self.partner_dropout = float(partner_dropout)
        if not 0.0 <= self.partner_dropout < 1.0:
            raise ValueError("partner_dropout must be in [0, 1)")
        if self.partner_dropout > 0 and not self.cross_stream_proj:
            raise ValueError("partner_dropout requires cross_stream_proj")

        self.image_slot_proj = bool(image_slot_proj)
        if self.image_slot_proj and not self.cross_stream_proj:
            raise ValueError("image_slot_proj requires cross_stream_proj")
        self.render_proj_hidden = int(render_proj_hidden)
        if self.render_proj_hidden < 0:
            raise ValueError("render_proj_hidden must be nonnegative")

        self.slot_dropout = self._normalize_slot_dropout(slot_dropout)
        if self.slot_dropout is not None:
            if not self.image_slot_proj:
                raise ValueError("slot_dropout requires image_slot_proj")
            if self.partner_dropout > 0:
                raise ValueError("Set only one of slot_dropout and partner_dropout")
        self.union_ffn_adapter_enabled = bool(union_ffn_adapter)
        self.union_ffn_bottleneck = int(union_ffn_bottleneck)
        self.attn1_lora_rank = int(attn1_lora_rank)
        self.unfreeze_union_adapter = bool(unfreeze_union_adapter)
        self.ffn_lora_rank = int(ffn_lora_rank)
        self.ffn_lora_blocks = str(ffn_lora_blocks)

        for name in self.streams:
            if name not in MODALITIES[1:]:
                raise ValueError(f"Unknown modality {name!r}")
        if len(set(self.streams)) != len(self.streams):
            raise ValueError("Render stream names must be unique")
        if int(lora_rank) <= 0:
            raise ValueError("LoRA rank must be positive")
        if self.attn1_lora_rank < 0 or self.ffn_lora_rank < 0:
            raise ValueError("Attention and FFN LoRA ranks must be nonnegative")
        if self.ffn_lora_blocks != "last6":
            raise ValueError("FFN LoRA supports only the last6 block selection")
        if self.unfreeze_union_adapter and not self.union_ffn_adapter_enabled:
            raise ValueError("Enable union_ffn_adapter before unfreezing it")
        if self.context_dim != CONTEXT_DIM:
            raise ValueError(f"Expected context width {CONTEXT_DIM}")

        self.union_ffn_mounts = 0
        if self.union_ffn_adapter_enabled:
            self.union_ffn_mounts = attach_union_ffn_adapters(
                self.blocks, width=self.hidden_size, bottleneck=self.union_ffn_bottleneck
            )

        n_slots = 1 + int(self.cross_stream_proj) + int(self.image_slot_proj)
        proj_in = n_slots * CONTEXT_DIM
        if self.render_proj_hidden > 0:
            self.render_proj = nn.Sequential(
                nn.Linear(proj_in, self.render_proj_hidden),
                nn.GELU(),
                nn.Linear(self.render_proj_hidden, CONTEXT_DIM),
            )
            last = self.render_proj[-1]
        else:
            self.render_proj = nn.Linear(proj_in, CONTEXT_DIM)
            last = self.render_proj
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if not self.render_proj_enabled:
            self.render_proj.requires_grad_(False)

        self.modality_embeddings = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(CONTEXT_DIM)) for name in MODALITIES}
        )

        self.lora_mounts = attach_lora(self.blocks, rank=lora_rank, targets=lora_targets)
        self.attn1_lora_mounts = 0
        if self.attn1_lora_rank > 0:
            self.attn1_lora_mounts = attach_attention_lora(
                self.blocks, attention="attn1", rank=self.attn1_lora_rank, targets=lora_targets
            )
        self.ffn_lora_mounts = 0
        if self.ffn_lora_rank > 0:
            self.ffn_lora_mounts = attach_moe_ffn_lora(
                self.blocks, rank=self.ffn_lora_rank, block_selection=self.ffn_lora_blocks
            )
        self._zero_modality = False
        self.gradient_checkpointing = False

    @staticmethod
    def _normalize_slot_dropout(spec) -> tuple[float, ...] | None:

        if spec is None:
            return None
        if not isinstance(spec, dict):
            raise TypeError("slot_dropout must be a dictionary")
        missing = [k for k in SLOT_STATES if k not in spec]
        unknown = sorted(set(spec) - set(SLOT_STATES))
        if missing or unknown:
            raise ValueError(
                f"The slot_dropout keys differ from the specification with missing keys {missing} and unknown keys {unknown}"
            )
        probs = tuple(float(spec[k]) for k in SLOT_STATES)
        if any(p < 0.0 for p in probs):
            raise ValueError("Slot probabilities must be nonnegative")
        if abs(sum(probs) - 1.0) > 1e-9:
            raise ValueError("Slot probabilities must sum to one")
        return probs

    def _roll_slots(self, drop_image: bool) -> tuple[bool, bool]:

        i = int(torch.multinomial(torch.tensor(self.slot_dropout), 1))
        state = SLOT_STATES[i]
        return (
            state in ("drop_partner", "drop_both"),
            drop_image or state in ("drop_image", "drop_both"),
        )

    @property
    def context_len(self) -> int:
        return IMAGE_CONTEXT_LEN + self.render_tokens * len(self.streams)

    def load_u0_render_checkpoint(self, checkpoint: dict) -> None:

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
            if name.startswith(("render_proj.", "modality_embeddings."))
            or name.endswith(("lora_A", "lora_B"))
        }
        missing = set(incompatible.missing_keys)
        unexpected = set(incompatible.unexpected_keys)
        if missing != allowed_missing or unexpected:
            raise RuntimeError(
                "U0 strict-load mismatch:"
                f"missing-only-in-model={sorted(missing - allowed_missing)}, "
                f"expected-but-present={sorted(allowed_missing - missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
        for block in self.blocks:
            name = "moe" if block.use_moe else "mlp"
            wrapped = getattr(block, name)
            if not isinstance(wrapped, FFNWithUnionAdapter):
                raise RuntimeError("Expected an FFN layer wrapped in a union adapter")
            wrapped.adapter.requires_grad_(self.unfreeze_union_adapter)

    def embed_render(
        self,
        tokens: torch.Tensor,
        stream: str,
        partner: torch.Tensor | None = None,
        drop_partner: bool = False,
        image_slot: torch.Tensor | None = None,
        drop_image_slot: bool = False,
    ) -> torch.Tensor:

        if tokens.ndim != 3:
            raise ValueError("Expected a batch of token sequences with three dimensions")
        if tokens.shape[1] != self.render_tokens:
            raise ValueError(f"Expected {self.render_tokens} render tokens per stream")
        if tokens.shape[-1] != CONTEXT_DIM:
            raise ValueError(f"Expected token width {CONTEXT_DIM}")
        out = tokens
        if self.render_proj_enabled:
            if self.cross_stream_proj:
                p = torch.zeros_like(tokens) if (partner is None or drop_partner) else partner
                slots = [out, p]
                if self.image_slot_proj:
                    slots.append(
                        torch.zeros_like(tokens)
                        if (image_slot is None or drop_image_slot)
                        else image_slot
                    )
                out = out + self.render_proj(torch.cat(slots, dim=-1))
            else:
                out = out + self.render_proj(out)
        if not self._zero_modality:
            out = out + self.modality_embeddings[stream].to(out.dtype)
        return out

    def build_context(
        self,
        image_context: torch.Tensor,
        render_tokens: dict[str, torch.Tensor] | None,
        *,
        drop_image: bool = False,
        active_streams: tuple[str, ...] | None = None,
        force_drop_partner: bool = False,
        force_drop_image_slot: bool = False,
        photo_slot_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        img = image_context
        if drop_image:
            img = torch.zeros_like(img)

        image_slot = None
        if self.image_slot_proj:
            image_slot = img[:, 1:, :]
            if image_slot.shape[1] != self.render_tokens:
                raise ValueError("The number of image patches must match the render token count")
        if photo_slot_override is not None:
            if not self.image_slot_proj:
                raise ValueError("Enable image_slot_proj before overriding the photo slot")

            if photo_slot_override.shape[1] == self.render_tokens + 1:
                image_slot = photo_slot_override[:, 1:, :]
            elif photo_slot_override.shape[1] == self.render_tokens:
                image_slot = photo_slot_override
            else:
                raise ValueError(
                    f"The photo slot must contain {self.render_tokens} patch tokens with an optional class token"
                )
            image_slot = image_slot.to(img.dtype)
        if not self._zero_modality:
            img = img + self.modality_embeddings["image"].to(img.dtype)
        if render_tokens is None:
            return img

        active = self.streams if active_streams is None else tuple(active_streams)
        unknown = [n for n in active if n not in self.streams]
        if unknown:
            raise ValueError(f"Unknown active streams {unknown}. Available streams are {self.streams}")
        if len(set(active)) != len(active):
            raise ValueError("Active streams must be unique")
        if not active:
            raise ValueError("Use drop_render to disable all render streams")
        parts = [img]

        roll_partner, roll_image = False, drop_image
        if self.slot_dropout is not None:
            if self.training and not (force_drop_partner or force_drop_image_slot):
                roll_partner, roll_image = self._roll_slots(drop_image)
        elif self.training and self.partner_dropout > 0 and not force_drop_partner:
            roll_partner = float(torch.rand(())) < self.partner_dropout
        drop_partner = bool(self.cross_stream_proj and (force_drop_partner or roll_partner))
        drop_image_slot = bool(self.image_slot_proj and (force_drop_image_slot or roll_image))
        for name in self.streams:
            if name not in active:
                continue
            if name not in render_tokens:
                raise ValueError(f"Missing render tokens for {name}")
            partner = None
            if self.cross_stream_proj:
                others = [o for o in self.streams if o != name and o in active and o in render_tokens]
                partner = render_tokens[others[0]] if others else None
            parts.append(
                self.embed_render(
                    render_tokens[name], name, partner, drop_partner, image_slot, drop_image_slot
                )
            )
        return torch.cat(parts, dim=1)

    def _stream_key_logit_bias(self, cond, active, bias_map):

        expected = IMAGE_CONTEXT_LEN + self.render_tokens * len(active)
        if cond.shape[1] != expected:
            raise ValueError(f"Expected combined context length {expected}")
        parts = [cond.new_zeros(IMAGE_CONTEXT_LEN)]
        for name in active:
            parts.append(cond.new_full((self.render_tokens,), float(bias_map.get(name, 0.0))))
        return torch.cat(parts)

    def _dit_forward_with_stream_bias(self, x, t, contexts, active, bias_map, **kwargs):

        cond = contexts["main"]
        t = self.t_embedder(t, condition=kwargs.get("guidance_cond"))
        x = self.x_embedder(x)
        if self.use_pos_emb:
            x = x + self.pos_embed.to(x.dtype)
        if self.use_attention_pooling:
            c = t + self.extra_embedder(self.pooler(cond, None))
        else:
            c = t
        if self.with_decoupled_ca:
            cond = torch.cat([cond, self.additional_cond_proj(contexts["additional"])], dim=1)
        x = torch.cat([c, x], dim=1)
        bias = self._stream_key_logit_bias(cond, active, bias_map)
        skips = []
        for layer, block in enumerate(self.blocks):
            skip = None if layer <= self.depth // 2 else skips.pop()
            x = block(x, c, cond, skip_value=skip, key_logit_bias=bias)
            if layer < self.depth // 2:
                skips.append(x)
        return self.final_layer(x)

    def forward(
        self,
        x,
        t,
        contexts,
        *,
        render_tokens=None,
        drop_render: bool = False,
        drop_image: bool = False,
        active_streams: tuple[str, ...] | None = None,
        stream_bias: dict | None = None,
        drop_partner: bool = False,
        drop_image_slot: bool = False,
        photo_slot_override: torch.Tensor | None = None,
        **kwargs,
    ):

        image_context = contexts["main"]
        if image_context.shape[1] != IMAGE_CONTEXT_LEN:
            raise ValueError(f"Expected {IMAGE_CONTEXT_LEN} image tokens")
        if image_context.shape[-1] != CONTEXT_DIM:
            raise ValueError(f"Expected context width {CONTEXT_DIM}")
        if drop_render and drop_image:
            raise ValueError("Keep at least one of the image and render conditions")
        if isinstance(render_tokens, torch.Tensor):
            if len(self.streams) != 1:
                raise ValueError(
                    "Supply a mapping from stream names to tensors for multiple render streams"
                )
            render_tokens = {self.streams[0]: render_tokens}
        merged = dict(contexts)
        merged["main"] = self.build_context(
            image_context,
            None if drop_render else render_tokens,
            drop_image=drop_image,
            active_streams=active_streams,
            force_drop_partner=drop_partner,
            force_drop_image_slot=drop_image_slot,
            photo_slot_override=photo_slot_override,
        )

        if stream_bias:
            if drop_render or render_tokens is None:
                raise ValueError("Stream bias requires active render tokens")
            if self.gradient_checkpointing and self.training:
                raise ValueError(
                    "Stream bias is incompatible with gradient checkpointing during training"
                )
            active = self.streams if active_streams is None else tuple(active_streams)
            unknown = set(stream_bias) - set(active)
            if unknown:
                raise ValueError(f"The stream bias refers to inactive streams {sorted(unknown)}")
            return self._dit_forward_with_stream_bias(x, t, merged, active, stream_bias, **kwargs)
        if not self.gradient_checkpointing or not self.training:
            return super().forward(x, t, merged, **kwargs)
        return self._checkpointed_dit_forward(x, t, merged, **kwargs)

    def _checkpointed_dit_forward(self, x, t, contexts, **kwargs):

        from torch.utils.checkpoint import checkpoint

        cond = contexts["main"]
        t = self.t_embedder(t, condition=kwargs.get("guidance_cond"))
        x = self.x_embedder(x)
        if self.use_pos_emb:
            x = x + self.pos_embed.to(x.dtype)
        if self.use_attention_pooling:
            c = t + self.extra_embedder(self.pooler(cond, None))
        else:
            c = t
        if self.with_decoupled_ca:
            cond = torch.cat([cond, self.additional_cond_proj(contexts["additional"])], dim=1)
        x = torch.cat([c, x], dim=1)

        skips = []
        for layer, block in enumerate(self.blocks):
            skip = None if layer <= self.depth // 2 else skips.pop()
            if skip is None:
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

    def modality_separation(self) -> dict[str, float]:

        out: dict[str, float] = {}
        names = list(MODALITIES)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                va = self.modality_embeddings[a].detach().float()
                vb = self.modality_embeddings[b].detach().float()
                na, nb = float(va.norm()), float(vb.norm())
                denominator = max(na, nb, 1e-12)
                out[f"cos_{a}_{b}"] = (
                    float(torch.dot(va, vb) / max(na * nb, 1e-12)) if na > 0 and nb > 0 else 0.0
                )
                out[f"reldist_{a}_{b}"] = float((va - vb).norm()) / denominator
        return out

    def modality_norm_ratio(self, reference_rms: float) -> dict[str, float]:

        out = {}
        for name in MODALITIES:
            value = float(self.modality_embeddings[name].detach().float().norm())
            out[name] = value / max(reference_rms * (CONTEXT_DIM**0.5), 1e-12)
        return out
