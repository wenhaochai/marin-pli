# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Multi-head GAU (MH-GAU) architecture variant for ``ARCH=mhgau``, ported from the nanotb leader nanotb-03/exp01.

Every layer is one gated attention block; there is no FFN sublayer:

    h  = RMSNorm(x)
    U  = silu(h W_u)                                 width E = heads * head_dim
    Q  = RoPE(RMSNorm_hd(h W_q)),  K = RoPE(RMSNorm_hd(h W_k)),  V = h W_v     (heads x head_dim each)
    AV = causal softmax attention per head, scale 1 / sqrt(head_dim)
    x <- x + RMSNorm((U * AV) W_o)

Q and K come from separate projections (no shared ``z`` as in GAU-alpha) and V is linear, so the attention is a standard
multi-head attention with ``head_dim_v == head_dim_q``: it reuses Levanter's ``Attention`` projections, QK-norm, RoPE and
kernels (the configured ``attn_backend``, e.g. FA4 THD). The model keeps Qwen3's token embedding, final RMSNorm, untied
``lm_head`` and hybrid pre/post-norm. MuonH puts ``w_u`` and the attention projections in its ``muonh`` group.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
import jax.random as jrandom

import haliax.nn as hnn
from haliax import Axis, NamedArray
from haliax.jax_utils import maybe_rng_split, named_call, shaped_rng_split
from haliax.nn.scan import BlockFoldable, BlockSeq, Stacked

from levanter.layers.attention import Attention, AttentionMask, dot_product_attention
from levanter.models.llama import LlamaEmbedding, LlamaTransformer, _checkpoint_name
from levanter.models.lm_model import LmConfig
from levanter.models.qwen import Qwen3Config, Qwen3LMHeadModel


@LmConfig.register_subclass("qwen3_mhgau")
@dataclass(frozen=True)
class MhGauQwen3Config(Qwen3Config):
    """Qwen3-recipe MH-GAU model: ``num_layers`` gated attention blocks of ``num_heads x head_dim``, no FFN."""

    def __post_init__(self):
        super().__post_init__()
        if self.num_kv_heads != self.num_heads:
            raise ValueError(f"MH-GAU gates every query head's output: num_kv_heads={self.num_kv_heads} != num_heads")

    @property  # type: ignore[override]
    def model_type(self):
        return MhGauQwen3LMHeadModel

    @property
    def gau_width(self) -> int:
        return self.num_heads * self.actual_head_size

    def flops_per_token(self, vocab_size: int, context_length: int):
        """Analytic forward FLOPs per token, Megatron-LM convention as in ``lm_flops_per_token``."""
        d, e = self.hidden_dim, self.gau_width
        proj = 2 * 5 * d * e  # W_u, W_q, W_k, W_v and W_o
        attn = 2 * context_length * e + 3 * context_length * self.num_heads + 2 * context_length * e
        return self.num_layers * (proj + attn) + 2 * d * vocab_size

    def total_trainable_params(self, vocab_size: int):
        d, e = self.hidden_dim, self.gau_width
        per_layer = 5 * d * e + 2 * self.actual_head_size + (2 * d if self.hybrid_norm else d)
        transformer = self.num_layers * per_layer + d + (d if self.input_embedding_norm else 0)
        token_embedding = vocab_size * d
        return transformer + token_embedding + (0 if self.tie_word_embeddings else token_embedding)


class MhGauUnit(eqx.Module):
    """``O = W_o(silu(x W_u) * MHA(x))`` with Levanter's ``Attention`` supplying W_q, W_k, W_v, W_o and QK-norm/RoPE."""

    attn: Attention
    w_u: hnn.Linear
    act: Callable = eqx.field(static=True)

    @staticmethod
    def init(config: MhGauQwen3Config, *, key) -> MhGauUnit:
        k_a, k_u = jrandom.split(key, 2)
        attn_config = config.attention_config()
        attn = Attention.init(attn_config, key=k_a)
        w_u = hnn.Linear.init(
            In=config.Embed, Out=(attn_config.Heads, attn_config.HeadSize), key=k_u, use_bias=False, out_first=True
        )
        return MhGauUnit(attn, w_u, config.activation_function.to_fn())

    @named_call
    def __call__(
        self,
        x: NamedArray,
        mask: NamedArray | AttentionMask | None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> NamedArray:
        k_qkv, k_u, k_o = maybe_rng_split(key, 3)
        cfg = self.attn.config
        q, k, v = self.attn._compute_qkv(x, key=k_qkv, pos_ids=pos_ids)
        q = q.rearrange((..., "kv_head", "q_heads_per_group", "position", "head_size"))
        k = k.rearrange((..., "kv_head", "position", "head_size")).rename({"position": "key_position"})
        v = v.rearrange((..., "kv_head", "position", "head_size")).rename({"position": "key_position"})
        av = dot_product_attention(
            "position",
            "key_position",
            "head_size",
            q,
            k,
            v,
            mask,
            attention_dtype=jnp.float32 if cfg.upcast_attn else x.dtype,
            attn_backend=cfg.attn_backend,
            flash_block_size=cfg.flash_attention_block_size,
            scaling_factor=cfg.scaling_factor,
            logits_soft_cap=cfg.logits_soft_cap,
            inference=True,
            prng=key,
        )
        av = av.flatten_axes(("kv_head", "q_heads_per_group"), "heads").astype(x.dtype)
        u = self.act(self.w_u(x, key=k_u))
        return self.attn.o_proj(u * av, key=k_o)


class MhGauDecoderLayer(eqx.Module):
    """One MH-GAU block with Qwen3's RMSNorm and hybrid pre/post-norm placement."""

    config: MhGauQwen3Config = eqx.field(static=True)
    gau: MhGauUnit
    input_layernorm: hnn.RmsNorm
    post_gau_layernorm: hnn.RmsNorm | None = None

    @staticmethod
    def init(config: MhGauQwen3Config, *, key) -> MhGauDecoderLayer:
        ln_post = config.mk_LayerNorm(config.Embed) if config.hybrid_norm else None
        return MhGauDecoderLayer(config, MhGauUnit.init(config, key=key), config.mk_LayerNorm(config.Embed), ln_post)

    @named_call
    def __call__(
        self,
        x: NamedArray,
        mask: NamedArray | AttentionMask | None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> NamedArray:
        out = _checkpoint_name(self.gau(self.input_layernorm(x), mask=mask, key=key, pos_ids=pos_ids), "attn_out")
        if self.post_gau_layernorm is not None:
            out = self.post_gau_layernorm(out)
        return x + out


class MhGauTransformer(LlamaTransformer):
    config: MhGauQwen3Config = eqx.field(static=True)  # pyrefly: ignore[bad-override]
    layers: BlockFoldable[MhGauDecoderLayer]  # pyrefly: ignore[bad-override]
    norm: hnn.RmsNorm

    @staticmethod
    def init(config: MhGauQwen3Config, *, key) -> MhGauTransformer:  # pyrefly: ignore[bad-override]
        S = Stacked if config.scan_layers else BlockSeq
        layers = S.init(config.Layers, MhGauDecoderLayer, gradient_checkpointing=config.gradient_checkpointing)(
            config, key=shaped_rng_split(key, config.num_layers)
        )
        return MhGauTransformer(config, layers, config.mk_LayerNorm(config.Embed))


class MhGauQwen3LMHeadModel(Qwen3LMHeadModel):
    @classmethod
    def init(cls, Vocab: Axis, config: MhGauQwen3Config, *, key) -> MhGauQwen3LMHeadModel:  # type: ignore[override]
        k_t, k_emb = jrandom.split(key, 2)
        transformer = MhGauTransformer.init(config, key=k_t)
        embeddings = LlamaEmbedding.init(Vocab, config, key=k_emb)
        lm_head = None
        if not config.tie_word_embeddings:
            lm_head = hnn.Linear.init(In=config.Embed, Out=Vocab, key=k_emb, use_bias=False, out_first=True)
        return cls(transformer, embeddings, lm_head)
