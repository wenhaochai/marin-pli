# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Gated Attention Unit (GAU-alpha) architecture variant for ``ARCH=gau`` (Run C).

Implements the quadratic single-head Gated Attention Unit of Hua, Dai, Liu, Le (2022, arXiv 2202.10447) with the
GAU-alpha entropy-invariant softmax scaling of Su Jianlin (kexue.fm/archives/8934, 9052):

    U = silu(X W_u)                                       in R^{n x e},  e = gau_hidden_dim or gau_expansion * d
    V = silu(X W_v)                                       in R^{n x e}
    Z = silu(X W_z)                                       in R^{n x s},  s = gau_query_key_dim (128)
    Q = RoPE(Z * gamma_q + beta_q)                        in R^{n x s}
    K = RoPE(Z * gamma_k + beta_k)                        in R^{n x s}
    A_i = softmax(scale_i * q_i K^T + causal_mask_i)      scale_i = max(1, log(m_i) / log(512)) / sqrt(s)
    O = (U * (A V)) W_o                                   in R^{n x d}

``m_i`` is the number of keys query ``i`` attends to: ``i + 1`` for an unpacked row, and the 1-indexed position of
``i`` inside its document when packed documents carry ``segment_ids`` (kexue.fm/archives/8823 and 9019). The scale is
applied to each query row (in fp32) before the attention kernel, so the kernels themselves compute plain ``Q K^T``.

Each baseline Transformer block (Attention + FFN) is replaced by two GAU layers (``num_layers = 2 * baseline_layers``),
keeping the same RMSNorm type and hybrid pre/post-norm placement (1 pre-norm + 1 post-norm per GAU layer when
``hybrid_norm=True``), the same token embeddings, final RMSNorm, and untied ``lm_head``.

Multi-head GAU (``gau_num_heads = h > 1``) keeps every parameter shape: ``Q``, ``K`` (width ``s``) split head-major into
``h`` heads of ``s / h`` and ``V`` (width ``e``) into ``h`` heads of ``e / h``. Each head applies RoPE over its own
``s / h`` dims and its own causal softmax with scale ``max(1, log(m_i) / log(512)) / sqrt(s / h)``; the per-head
outputs are concatenated head-major back to width ``e`` before the gate ``U``. ``h = 1`` is the single-head unit.

MuonH grouping:
    - ``muonh``: ``w_u``, ``w_v``, ``w_z``, ``w_o`` (all 2D ``hnn.Linear`` weights)
    - ``adam``: ``embeddings.token_embeddings``, ``gamma_q``, ``beta_q``, ``gamma_k``, ``beta_k``, all RMSNorm weights
    - ``adamh``: ``lm_head``

Because Levanter's fused FA4/CuTe and pure-JAX FlashAttention kernels assume ``head_dim_v == head_dim_q <= 128``
whereas GAU uses ``s = 128`` for Q/K and ``e = 1024`` or ``1200`` for V, ``gau_dot_product_attention`` implements a 2D
block-wise causal FlashAttention-2 kernel (``custom_vjp``) supporting arbitrary ``Key != Value`` dimensions with fp32
softmax statistics, packed-document ``segment_ids`` masking, and ``flash_o`` / ``flash_ell`` checkpoint names for
``REMAT=flash``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrandom

import haliax as hax
import haliax.nn as hnn
from haliax import Axis, NamedArray, ds
from haliax.jax_utils import maybe_rng_split, named_call, shaped_rng_split, tree_checkpoint_name
from haliax.nn.scan import BlockFoldable, BlockSeq, Stacked

from levanter.layers.attention import AttentionMask
from levanter.layers.attention_mask import materialize_mask
from levanter.layers.rotary import RotaryEmbeddings
from levanter.models.llama import LlamaEmbedding, LlamaTransformer, _checkpoint_name
from levanter.models.lm_model import LmConfig
from levanter.models.qwen import Qwen3Config, Qwen3LMHeadModel


def _gau_vanilla_attention(
    QPos: Axis,
    KPos: Axis,
    Key: Axis,
    q: NamedArray,
    k: NamedArray,
    v: NamedArray,
    mask: AttentionMask | NamedArray | None,
) -> NamedArray:
    """Exact single-head causal attention for arbitrary Key != Value axes (used for short sequences / tests)."""
    scores = hax.dot(q, k, axis=Key).astype(jnp.float32)
    m = materialize_mask(mask, QPos, KPos)
    if m is not None:
        scores = hax.where(m, scores, -1e10)
    probs = hax.nn.softmax(scores, axis=KPos)
    if m is not None:
        has_valid = hax.any(m, axis=KPos)
        probs = hax.where(has_valid, probs, 0.0)
    out = hax.dot(probs.astype(v.dtype), v, axis=KPos)
    batch_axes = cast(tuple[Axis, ...], hax.eliminate_axes(q.axes, (QPos, Key)))
    val_axes = cast(tuple[Axis, ...], hax.eliminate_axes(v.axes, (*batch_axes, KPos)))
    return out.rearrange((*batch_axes, QPos, *val_axes)).astype(v.dtype)


@eqx.filter_custom_vjp
def _gau_flash_attention(
    qkv: tuple[NamedArray, NamedArray, NamedArray],
    QPos: Axis,
    KPos: Axis,
    Key: Axis,
    Value: Axis,
    mask: AttentionMask | NamedArray | None,
    block_size: int,
) -> NamedArray:
    return _gau_flash_attention_forward(None, qkv, QPos, KPos, Key, Value, mask, block_size)[0]


@named_call
def _gau_flash_attention_forward(
    ignore,
    qkv: tuple[NamedArray, NamedArray, NamedArray],
    QPos: Axis,
    KPos: Axis,
    Key: Axis,
    Value: Axis,
    mask: AttentionMask | NamedArray | None,
    block_size: int,
):
    del ignore
    q, k, v = qkv
    if QPos.size % block_size != 0 or KPos.size % block_size != 0:
        raise ValueError(
            f"GAU flash attention requires QPos={QPos.size} and KPos={KPos.size} divisible by block_size={block_size}"
        )

    Tr = QPos.size // block_size
    Tc = KPos.size // block_size
    batch_axes = cast(tuple[Axis, ...], hax.eliminate_axes(q.axes, (QPos, Key)))
    out_axes = (*batch_axes, QPos, Value)

    o = hax.auto_sharded(hax.zeros(out_axes, v.dtype))
    ell = hax.auto_sharded(hax.zeros((*batch_axes, QPos), jnp.float32))
    is_causal = isinstance(mask, AttentionMask) and mask.is_causal
    if isinstance(mask, AttentionMask) and mask.is_causal and mask.causal_offset is not None:
        raise NotImplementedError("GAU flash attention does not support non-zero causal_offset")

    @named_call
    def do_q_block(state):
        i, o, ell = state
        q_i = q[QPos, ds.block(i, block_size)]
        QPosBlock = QPos.resize(block_size)
        row_axes = (*batch_axes, QPosBlock)

        o_i = hax.zeros((*batch_axes, QPosBlock, Value), jnp.float32)
        sumexp_i = hax.zeros(row_axes, jnp.float32)
        max_i = hax.full(row_axes, -jnp.inf, jnp.float32)

        @named_call
        def do_kv_block(inner_state):
            i, j, o_i, q_i, sumexp_i, old_max_i = inner_state
            k_j = k[KPos, ds.block(j, block_size)]
            v_j = v[KPos, ds.block(j, block_size)]

            attn_ij = hax.dot(q_i, k_j, axis=Key).astype(jnp.float32)
            mask_ij = None
            if mask is not None:
                mask_ij = materialize_mask(
                    mask,
                    QPos,
                    KPos,
                    q_slice=ds.block(i, block_size),
                    k_slice=ds.block(j, block_size),
                )
                if mask_ij is not None:
                    attn_ij = hax.where(mask_ij, attn_ij, -1e10)

            block_max = hax.max(attn_ij, axis=KPos.name)
            new_max_i = hax.maximum(old_max_i, block_max)
            # Guard -inf - (-inf) on fully-masked blocks.
            safe_max = hax.where(hax.isfinite(new_max_i), new_max_i, 0.0)
            p_ij = hax.exp(attn_ij - safe_max)
            if mask_ij is not None:
                p_ij = hax.where(mask_ij, p_ij, 0.0)
            exp_diff = hax.where(
                hax.isfinite(old_max_i),
                hax.exp(old_max_i - safe_max),
                0.0,
            ).rearrange(row_axes)

            rowsum = hax.sum(p_ij, axis=KPos.name).rearrange(row_axes)
            sumexp_i = exp_diff * sumexp_i + rowsum
            o_term = hax.dot(p_ij.astype(v_j.dtype), v_j, axis=KPos.name).astype(jnp.float32).rearrange(o_i.axes)
            o_i = exp_diff * o_i + o_term
            return (i, j + 1, o_i, q_i, sumexp_i, new_max_i)

        j_end = jnp.minimum(i + 1, Tc) if is_causal else Tc
        _, _, o_i, _, sumexp_i, max_i = jax.lax.while_loop(
            lambda st: st[1] < j_end,
            do_kv_block,
            (i, 0, o_i, q_i, sumexp_i, max_i),
        )

        safe_sum = hax.where(sumexp_i > 0, sumexp_i, 1.0)
        o_i_norm = hax.where(sumexp_i > 0, o_i / safe_sum, 0.0).astype(v.dtype)
        ell_i = hax.where(sumexp_i > 0, max_i + hax.log(safe_sum), 0.0).astype(jnp.float32)

        o = o.updated_slice({QPos: i * block_size}, o_i_norm)
        ell = ell.updated_slice({QPos: i * block_size}, ell_i)
        return i + 1, o, ell

    _, o, ell = jax.lax.while_loop(lambda st: st[0] < Tr, do_q_block, (0, o, ell))

    # Checkpoint names match Levanter's REMAT=flash policy (save_block_internals=["flash_o", "flash_ell"]).
    o = tree_checkpoint_name(o, "flash_o")
    ell = tree_checkpoint_name(ell, "flash_ell")
    return o, (o, ell)


@named_call
def _gau_flash_attention_backward(
    residuals,
    grad_in: NamedArray,
    ignore,
    qkv: tuple[NamedArray, NamedArray, NamedArray],
    QPos: Axis,
    KPos: Axis,
    Key: Axis,
    Value: Axis,
    mask: AttentionMask | NamedArray | None,
    block_size: int,
):
    del ignore
    O, L = residuals
    q, k, v = qkv
    dO = grad_in

    Tr = QPos.size // block_size
    Tc = KPos.size // block_size
    is_causal = isinstance(mask, AttentionMask) and mask.is_causal

    # Reduce over Value (width e), NOT Key (width s).
    D = hax.sum(dO.astype(jnp.float32) * O.astype(jnp.float32), axis=Value)

    dQ = hax.auto_sharded(hax.zeros(q.axes, jnp.float32))
    dK = hax.auto_sharded(hax.zeros(k.axes, jnp.float32))
    dV = hax.auto_sharded(hax.zeros(v.axes, jnp.float32))

    @named_call
    def do_kv_block(state):
        j, dQ, dK, dV = state
        k_j = k[KPos, ds.block(j, block_size)]
        v_j = v[KPos, ds.block(j, block_size)]
        dK_j = dK[KPos, ds.block(j, block_size)]
        dV_j = dV[KPos, ds.block(j, block_size)]

        @named_call
        def do_q_block(inner_state):
            i, j, dQ, dK_j, dV_j = inner_state
            q_i = q[QPos, ds.block(i, block_size)]
            dQ_i = dQ[QPos, ds.block(i, block_size)]
            dO_i = dO[QPos, ds.block(i, block_size)]
            L_i = L[QPos, ds.block(i, block_size)]
            D_i = D[QPos, ds.block(i, block_size)]

            attn_ij = hax.dot(q_i, k_j, axis=Key).astype(jnp.float32)
            mask_ij = None
            if mask is not None:
                mask_ij = materialize_mask(
                    mask,
                    QPos,
                    KPos,
                    q_slice=ds.block(i, block_size),
                    k_slice=ds.block(j, block_size),
                )
                if mask_ij is not None:
                    attn_ij = hax.where(mask_ij, attn_ij, -1e10)

            p_ij = hax.exp(attn_ij - L_i)
            if mask_ij is not None:
                p_ij = hax.where(mask_ij, p_ij, 0.0)

            # Contract Value (e) for dP_ij = dO_i @ V_j^T.
            dP_ij = hax.dot(dO_i, v_j, axis=Value).astype(jnp.float32)
            dAttn_ij = (p_ij * (dP_ij - D_i)).astype(q.dtype)

            dV_ji = hax.dot(p_ij.astype(v.dtype), dO_i, axis=QPos.name).astype(jnp.float32).rearrange(dV_j.axes)
            dK_ji = hax.dot(dAttn_ij, q_i, axis=QPos.name).astype(jnp.float32).rearrange(dK_j.axes)
            dQ_ij = hax.dot(dAttn_ij, k_j, axis=KPos.name).astype(jnp.float32).rearrange(dQ_i.axes)

            dV_j = dV_j + dV_ji
            dK_j = dK_j + dK_ji
            dQ = dQ.updated_slice({QPos: i * block_size}, dQ_i + dQ_ij)
            return i + 1, j, dQ, dK_j, dV_j

        i_start = j if is_causal else 0
        _, _, dQ, dK_j, dV_j = jax.lax.while_loop(
            lambda st: st[0] < Tr,
            do_q_block,
            (i_start, j, dQ, dK_j, dV_j),
        )
        dK = dK.updated_slice({KPos: j * block_size}, dK_j)
        dV = dV.updated_slice({KPos: j * block_size}, dV_j)
        return j + 1, dQ, dK, dV

    _, dQ, dK, dV = jax.lax.while_loop(lambda st: st[0] < Tc, do_kv_block, (0, dQ, dK, dV))
    return (dQ.astype(q.dtype), dK.astype(k.dtype), dV.astype(v.dtype))


_gau_flash_attention.def_fwd(_gau_flash_attention_forward)
_gau_flash_attention.def_bwd(_gau_flash_attention_backward)


def _gau_relu2_vanilla(QPos, KPos, Key, q, k, v, mask):
    """Dense ``sum_j relu(q_i . k_j)^2 v_j`` over the allowed keys (short sequences and tests)."""
    scores = hax.dot(q, k, axis=Key).astype(jnp.float32)
    p = hax.square(hax.nn.relu(scores))
    m = materialize_mask(mask, QPos, KPos)
    if m is not None:
        p = hax.where(m, p, 0.0)
    out = hax.dot(p.astype(v.dtype), v, axis=KPos)
    batch_axes = cast(tuple[Axis, ...], hax.eliminate_axes(q.axes, (QPos, Key)))
    val_axes = cast(tuple[Axis, ...], hax.eliminate_axes(v.axes, (*batch_axes, KPos)))
    return out.rearrange((*batch_axes, QPos, *val_axes)).astype(v.dtype)


@eqx.filter_custom_vjp
def _gau_relu2_attention(
    qkv: tuple[NamedArray, NamedArray, NamedArray],
    QPos: Axis,
    KPos: Axis,
    Key: Axis,
    Value: Axis,
    mask: AttentionMask | NamedArray | None,
    block_size: int,
) -> NamedArray:
    return _gau_relu2_forward(None, qkv, QPos, KPos, Key, Value, mask, block_size)[0]


@named_call
def _gau_relu2_forward(ignore, qkv, QPos, KPos, Key, Value, mask, block_size):
    """Block-wise ``O_i = sum_j relu(S_ij)^2 V_j`` (S = Q K^T, masked), the unnormalized kernel of the original GAU
    (Hua et al. 2022). No softmax statistics: the backward recomputes S from q and k."""
    del ignore
    q, k, v = qkv
    Tr, Tc = QPos.size // block_size, KPos.size // block_size
    batch_axes = cast(tuple[Axis, ...], hax.eliminate_axes(q.axes, (QPos, Key)))
    o = hax.auto_sharded(hax.zeros((*batch_axes, QPos, Value), v.dtype))
    is_causal = isinstance(mask, AttentionMask) and mask.is_causal

    def do_q_block(state):
        i, o = state
        q_i = q[QPos, ds.block(i, block_size)]
        QPosBlock = QPos.resize(block_size)
        o_i = hax.zeros((*batch_axes, QPosBlock, Value), jnp.float32)

        def do_kv_block(inner):
            j, o_i = inner
            k_j = k[KPos, ds.block(j, block_size)]
            v_j = v[KPos, ds.block(j, block_size)]
            p_ij = hax.square(hax.nn.relu(hax.dot(q_i, k_j, axis=Key).astype(jnp.float32)))
            if mask is not None:
                m_ij = materialize_mask(mask, QPos, KPos, q_slice=ds.block(i, block_size), k_slice=ds.block(j, block_size))
                if m_ij is not None:
                    p_ij = hax.where(m_ij, p_ij, 0.0)
            o_i = o_i + hax.dot(p_ij.astype(v_j.dtype), v_j, axis=KPos.name).astype(jnp.float32).rearrange(o_i.axes)
            return j + 1, o_i

        j_end = jnp.minimum(i + 1, Tc) if is_causal else Tc
        _, o_i = jax.lax.while_loop(lambda st: st[0] < j_end, do_kv_block, (0, o_i))
        return i + 1, o.updated_slice({QPos: i * block_size}, o_i.astype(v.dtype))

    _, o = jax.lax.while_loop(lambda st: st[0] < Tr, do_q_block, (0, o))
    o = tree_checkpoint_name(o, "flash_o")
    return o, None


@named_call
def _gau_relu2_backward(residuals, grad_in, ignore, qkv, QPos, KPos, Key, Value, mask, block_size):
    """dP = dO V^T; dV = P^T dO; dS = 2 relu(S) dP; dQ = dS K; dK = dS^T Q (P = relu(S)^2, masked)."""
    del ignore, residuals
    q, k, v = qkv
    dO = grad_in
    Tr, Tc = QPos.size // block_size, KPos.size // block_size
    is_causal = isinstance(mask, AttentionMask) and mask.is_causal
    dQ = hax.auto_sharded(hax.zeros(q.axes, jnp.float32))
    dK = hax.auto_sharded(hax.zeros(k.axes, jnp.float32))
    dV = hax.auto_sharded(hax.zeros(v.axes, jnp.float32))

    def do_kv_block(state):
        j, dQ, dK, dV = state
        k_j = k[KPos, ds.block(j, block_size)]
        v_j = v[KPos, ds.block(j, block_size)]
        dK_j = dK[KPos, ds.block(j, block_size)]
        dV_j = dV[KPos, ds.block(j, block_size)]

        def do_q_block(inner):
            i, dQ, dK_j, dV_j = inner
            q_i = q[QPos, ds.block(i, block_size)]
            dO_i = dO[QPos, ds.block(i, block_size)]
            dQ_i = dQ[QPos, ds.block(i, block_size)]
            r_ij = hax.nn.relu(hax.dot(q_i, k_j, axis=Key).astype(jnp.float32))
            if mask is not None:
                m_ij = materialize_mask(mask, QPos, KPos, q_slice=ds.block(i, block_size), k_slice=ds.block(j, block_size))
                if m_ij is not None:
                    r_ij = hax.where(m_ij, r_ij, 0.0)
            p_ij = r_ij * r_ij
            dP_ij = hax.dot(dO_i, v_j, axis=Value).astype(jnp.float32)
            dS_ij = (2.0 * r_ij * dP_ij).astype(q.dtype)
            dV_j = dV_j + hax.dot(p_ij.astype(v.dtype), dO_i, axis=QPos.name).astype(jnp.float32).rearrange(dV_j.axes)
            dK_j = dK_j + hax.dot(dS_ij, q_i, axis=QPos.name).astype(jnp.float32).rearrange(dK_j.axes)
            dQ_ij = hax.dot(dS_ij, k_j, axis=KPos.name).astype(jnp.float32).rearrange(dQ_i.axes)
            return i + 1, dQ.updated_slice({QPos: i * block_size}, dQ_i + dQ_ij), dK_j, dV_j

        i_start = j if is_causal else 0
        _, dQ, dK_j, dV_j = jax.lax.while_loop(lambda st: st[0] < Tr, do_q_block, (i_start, dQ, dK_j, dV_j))
        return j + 1, dQ, dK.updated_slice({KPos: j * block_size}, dK_j), dV.updated_slice({KPos: j * block_size}, dV_j)

    _, dQ, dK, dV = jax.lax.while_loop(lambda st: st[0] < Tc, do_kv_block, (0, dQ, dK, dV))
    return (dQ.astype(q.dtype), dK.astype(k.dtype), dV.astype(v.dtype))


_gau_relu2_attention.def_fwd(_gau_relu2_forward)
_gau_relu2_attention.def_bwd(_gau_relu2_backward)


def gau_relu2_attention(QPos, KPos, Key, Value, q, k, v, *, mask, block_size=1024) -> NamedArray:
    """``sum_j relu(q_i . k_j)^2 v_j`` over the allowed keys (original GAU kernel, before its 1/n normalization)."""
    tiles = block_size > 0 and min(QPos.size, KPos.size) >= block_size
    if tiles and QPos.size % block_size == 0 and KPos.size % block_size == 0:
        return _gau_relu2_attention((q, k, v), QPos, KPos, Key, Value, mask, block_size)
    return _gau_relu2_vanilla(QPos, KPos, Key, q, k, v, mask)


def _gau_packed_offsets(segment_ids: jax.Array, max_segments: int) -> tuple[jax.Array, jax.Array]:
    """cuDNN packed-layout ``(seqlen [B, M], offsets [B, M + 1])`` from contiguous-run ``segment_ids [B, T]``.

    Unused entries are -1. A row with more than ``M`` runs keeps its first ``M - 1`` runs and merges the rest into the
    last one, which then spans to the row end (every query keeps at least itself as a key, so no NaN).
    """
    T = segment_ids.shape[1]
    prev = jnp.concatenate([segment_ids[:, :1], segment_ids[:, :-1]], axis=1)
    is_start = (segment_ids != prev).at[:, 0].set(True)

    def row(st):
        starts = jnp.nonzero(st, size=max_segments, fill_value=-1)[0].astype(jnp.int32)
        nxt = jnp.concatenate([starts[1:], jnp.array([-1], jnp.int32)])
        nxt = jnp.where(nxt < 0, T, nxt)
        seqlen = jnp.where(starts >= 0, nxt - starts, -1)
        return seqlen, jnp.concatenate([starts, jnp.array([-1], jnp.int32)])

    return jax.vmap(row)(is_start)


def _gau_cudnn_vsplit_attention(
    QPos: Axis,
    KPos: Axis,
    Key: Axis,
    Value: Axis,
    q: NamedArray,
    k: NamedArray,
    v: NamedArray,
    mask: AttentionMask | NamedArray | None,
    chunk: int,
    max_segments: int,
    own_vjp: bool = False,
) -> NamedArray:
    """Single-head GAU attention through cuDNN flash attention (Hopper, cuDNN >= 9.10), owner 2026-11-27.

    cuDNN needs one V head width <= 256 per call, so V (width e) is zero-padded to ``n * chunk`` and split into ``n``
    heads of ``chunk``; Q and K (width s) are repeated ``n`` times. Each head computes the same softmax ``A`` and
    ``A V_j``, so the concatenated output equals ``A V`` (``Q K^T`` is recomputed ``n`` times). Packed documents use the
    packed layout (per-document causal attention, up to ``max_segments`` documents per row). ``q`` already carries the
    softmax scale, so cuDNN runs with scale 1. Runs per device in a shard_map over the batch axis.
    """
    from jax._src.cudnn.fused_attention_stablehlo import MaskType  # noqa: PLC0415
    from jax._src.cudnn.fused_attention_stablehlo import dot_product_attention as cudnn_attention  # noqa: PLC0415
    from jax.sharding import PartitionSpec  # noqa: PLC0415

    from haliax.partitioning import pspec_for_axis, shard_map  # noqa: PLC0415

    if not isinstance(mask, AttentionMask) or not mask.is_causal:
        raise NotImplementedError("GAU cuDNN attention needs a causal AttentionMask")
    batch_axes = cast(tuple[Axis, ...], hax.eliminate_axes(q.axes, (QPos, Key)))
    if len(batch_axes) != 1:
        raise NotImplementedError(f"GAU cuDNN attention needs exactly one batch axis (single head), got {batch_axes}")
    (Batch,) = batch_axes
    dtype = q.dtype  # cuDNN itself refuses anything but bf16/fp16
    e = Value.size
    n = -(-e // chunk)
    q_ = q.rearrange((Batch, QPos, Key)).array
    k_ = k.rearrange((Batch, KPos, Key)).array.astype(dtype)
    v_ = v.rearrange((Batch, KPos, Value)).array.astype(dtype)
    B, T = q_.shape[0], q_.shape[1]
    if mask.segment_ids is not None:
        seg = mask.segment_ids[0]
        if Batch.name not in seg.shape:
            seg = seg.broadcast_axis(Batch)
        seg_ = seg.rearrange((Batch, QPos.name)).array.astype(jnp.int32)
    else:
        seg_ = jnp.zeros((B, T), jnp.int32)

    def attend(qa, ka, va, sa):
        b = qa.shape[0]
        qh = jnp.broadcast_to(qa[:, :, None, :], (b, T, n, qa.shape[-1]))
        kh = jnp.broadcast_to(ka[:, :, None, :], (b, T, n, ka.shape[-1]))
        vh = jnp.pad(va, ((0, 0), (0, 0), (0, n * chunk - e))).reshape(b, T, n, chunk)
        seqlen, offsets = _gau_packed_offsets(sa, max_segments)
        out = cudnn_attention(
            qh,
            kh,
            vh,
            q_seqlen=seqlen,
            kv_seqlen=seqlen,
            q_offsets=offsets,
            kv_offsets=offsets,
            scale=1.0,
            mask_type=MaskType.PADDING_CAUSAL,
            qkv_layout="BTNH",
        )
        return out.reshape(b, T, n * chunk)[..., :e]

    # own_vjp: keep only the unexpanded q, k, v as residuals (not cuDNN's n-fold expanded inputs, output and statistics);
    # the backward reruns the cuDNN forward, then its backward. Off by default: cuDNN's own vjp, one forward fewer.
    @jax.custom_vjp
    def local(qa, ka, va, sa):
        return attend(qa, ka, va, sa)

    def local_fwd(qa, ka, va, sa):
        return attend(qa, ka, va, sa), (qa, ka, va, sa)

    def local_bwd(res, g):
        qa, ka, va, sa = res
        _, vjp = jax.vjp(lambda q, k, v: attend(q, k, v, sa), qa, ka, va)
        dq, dk, dv = vjp(g)
        return dq, dk, dv, None

    local.defvjp(local_fwd, local_bwd)

    if not own_vjp:
        local = attend
    mesh = hax.partitioning._get_mesh()
    if mesh is None or mesh.empty:
        out = local(q_, k_, v_, seg_)
    else:
        bspec = pspec_for_axis((Batch,))[0]
        spec3, spec2 = PartitionSpec(bspec, None, None), PartitionSpec(bspec, None)
        out = shard_map(local, mesh=mesh, in_specs=(spec3, spec3, spec3, spec2), out_specs=spec3, check_rep=False)(
            q_, k_, v_, seg_
        )
    out = tree_checkpoint_name(out, "flash_o")
    return hax.named(out, (Batch, QPos, Value)).astype(v.dtype)


def gau_dot_product_attention(
    QPos: Axis,
    KPos: Axis,
    Key: Axis,
    Value: Axis,
    q: NamedArray,
    k: NamedArray,
    v: NamedArray,
    *,
    mask: AttentionMask | NamedArray | None,
    block_size: int = 1024,
    impl: str = "flash",
    vsplit_chunk: int = 128,
    max_segments: int = 8,
    cudnn_own_vjp: bool = False,
) -> NamedArray:
    """Causal softmax attention with distinct Key (s) and Value (e) dimensions.

    ``q`` must already carry the softmax scale (see ``gau_query_scale``); the kernels compute plain ``Q K^T``. Every
    axis of ``q`` other than ``QPos`` and ``Key`` (batch, and the head axis of multi-head GAU) is a batch axis: each
    index of it gets its own softmax. ``impl="cudnn"`` runs cuDNN flash attention with V split into heads of
    ``vsplit_chunk`` (``_gau_cudnn_vsplit_attention``); ``"flash"`` the custom block-wise kernel.
    """
    if impl == "cudnn":
        return _gau_cudnn_vsplit_attention(QPos, KPos, Key, Value, q, k, v, mask, vsplit_chunk, max_segments, cudnn_own_vjp)
    tiles = block_size > 0 and min(QPos.size, KPos.size) >= block_size
    if tiles and QPos.size % block_size == 0 and KPos.size % block_size == 0:
        return _gau_flash_attention((q, k, v), QPos, KPos, Key, Value, mask, block_size)
    return _gau_vanilla_attention(QPos, KPos, Key, q, k, v, mask)


def gau_causal_prefix_length(Pos: Axis, mask: AttentionMask | NamedArray | None) -> NamedArray:
    """Number of keys each query attends to under GAU's causal mask (``m_i >= 1``).

    Without segment ids, ``m_i = i + 1``. With packed-document ``segment_ids`` (contiguous runs, as built from EOS
    tokens or by prepacking), ``m_i = i - start(i) + 1`` where ``start(i)`` is the first position of the run that holds
    ``i``. Position ids are not used: Levanter's training path leaves them as ``arange(Pos)``, which does not reset at
    document boundaries.
    """
    if not isinstance(mask, AttentionMask) or not mask.is_causal:
        raise ValueError(f"GAU needs a causal AttentionMask, got {type(mask).__name__}")
    if mask.causal_offset is not None or mask.explicit_mask is not None or mask.sliding_window is not None:
        raise NotImplementedError("GAU prefix lengths support only a plain causal mask with optional segment_ids")
    if mask.bidirectional_window is not None:
        raise NotImplementedError("GAU prefix lengths do not support bidirectional windows")
    idx = hax.arange(Pos)
    if mask.segment_ids is None:
        return idx + 1
    seg = mask.segment_ids[0]
    is_start = (seg != hax.roll(seg, 1, Pos)) | (idx == 0)
    start_marks = hax.where(is_start, idx, 0)
    start = hax.named(jax.lax.cummax(start_marks.array, axis=start_marks.axis_indices(Pos)), start_marks.axes)
    return idx - start + 1


def gau_query_scale(prefix_length: NamedArray, log_scale_base: float, query_key_dim: int) -> NamedArray:
    """Entropy-invariant softmax scale per query in fp32: ``max(1, log(m) / log(base)) / sqrt(s)``."""
    log_ratio = hax.log(prefix_length.astype(jnp.float32)) / math.log(log_scale_base)
    return hax.maximum(log_ratio, 1.0) / math.sqrt(query_key_dim)


@LmConfig.register_subclass("qwen3_gau")
@dataclass(frozen=True)
class GauQwen3Config(Qwen3Config):
    """Qwen3-matched GAU-alpha model: replaces each (Attn + FFN) block by two GAU layers."""

    gau_expansion: int = 2
    # Exact value/gate width e; overrides gau_expansion * hidden_dim when set.
    gau_hidden_dim: int | None = None
    gau_query_key_dim: int = 128
    gau_attn_block_size: int = 1024
    gau_log_scale_base: float = 512.0
    # Heads h: Q/K width s and V width e split into h heads of s/h and e/h; no parameter changes.
    gau_num_heads: int = 1
    # Attention kernel: "flash" (custom block-wise kernel) or "cudnn" (cuDNN flash attention, V split into heads of
    # gau_vsplit_chunk, single head only). Same math; no parameter changes.
    gau_attn_impl: str = "flash"
    gau_vsplit_chunk: int = 128
    # cuDNN's packed-layout backward allocates a workspace of B x max_segments x T x heads (w5398: 43 GB per call at 64,
    # 0.68 GB per segment slot). agenttraces_chat holds at most 5 documents per 32768-token window (eval: 3), so 8 is exact.
    gau_max_segments: int = 8
    gau_cudnn_own_vjp: bool = False
    # Attention function: "softmax" (GAU-alpha: softmax with the max(1, log_512 m) / sqrt(s) scale) or "relu2" (the
    # original GAU of Hua et al. 2022: A_ij = relu(q_i . k_j / sqrt(s))^2 / m_i, m_i = keys query i sees; owner 2026-11-27).
    gau_attn_fn: str = "softmax"

    def __post_init__(self):
        super().__post_init__()
        h = self.gau_num_heads
        if h < 1 or self.gau_query_key_dim % h or self.GauHidden.size % h or (self.gau_query_key_dim // h) % 2:
            raise ValueError(
                f"gau_num_heads={h}: needs s={self.gau_query_key_dim} and e={self.GauHidden.size} divisible by h, "
                "and an even s/h for RoPE"
            )
        if self.gau_attn_fn not in ("softmax", "relu2"):
            raise ValueError(f"gau_attn_fn={self.gau_attn_fn}: softmax | relu2")
        if self.gau_attn_fn == "relu2" and self.gau_attn_impl != "flash":
            raise ValueError("gau_attn_fn=relu2 runs on the block-wise kernel only (gau_attn_impl=flash)")
        if self.gau_attn_impl not in ("flash", "cudnn"):
            raise ValueError(f"gau_attn_impl={self.gau_attn_impl}: flash | cudnn")
        # chunk 256 (V head wider than the Q/K head 128) gave wrong outputs on cuDNN 9.19 / jax 0.11.1 (w5388 kcheck,
        # relative error 1.2), so V heads stay at most as wide as Q/K.
        if self.gau_attn_impl == "cudnn" and (h != 1 or self.gau_vsplit_chunk not in (64, 128)):
            raise ValueError("gau_attn_impl=cudnn needs gau_num_heads=1 and gau_vsplit_chunk 64 or 128")

    @property
    def GauHidden(self) -> Axis:
        size = self.gau_hidden_dim if self.gau_hidden_dim is not None else self.gau_expansion * self.hidden_dim
        return Axis(name="gau_hidden", size=size)

    @property
    def GauKey(self) -> Axis:
        return Axis(name="gau_key", size=self.gau_query_key_dim)

    @property
    def GauHead(self) -> Axis:
        return Axis(name="gau_head", size=self.gau_num_heads)

    @property
    def GauKeyHead(self) -> Axis:
        """Per-head Q/K axis; the whole ``GauKey`` for a single head."""
        if self.gau_num_heads == 1:
            return self.GauKey
        return Axis(name="gau_key_head", size=self.gau_query_key_dim // self.gau_num_heads)

    @property
    def GauValHead(self) -> Axis:
        """Per-head V axis; the whole ``GauHidden`` for a single head."""
        if self.gau_num_heads == 1:
            return self.GauHidden
        return Axis(name="gau_val_head", size=self.GauHidden.size // self.gau_num_heads)

    @property  # type: ignore[override]
    def model_type(self):
        return GauQwen3LMHeadModel

    def flops_per_token(self, vocab_size: int, context_length: int):
        """Analytic forward FLOPs per token using the same Megatron-LM convention as ``lm_flops_per_token``."""
        d = self.hidden_dim
        e = self.GauHidden.size
        s = self.gau_query_key_dim
        proj = 2 * (3 * d * e + d * s)
        # Full-map attention FLOPs per token over h heads: 2*S*s (QK^T) + 3*S*h (softmax) + 2*S*e (AV).
        attn = 2 * context_length * s + 3 * context_length * self.gau_num_heads + 2 * context_length * e
        lm_head = 2 * d * vocab_size
        return self.num_layers * (proj + attn) + lm_head

    def total_trainable_params(self, vocab_size: int):
        d = self.hidden_dim
        e = self.GauHidden.size
        s = self.gau_query_key_dim
        token_embedding = vocab_size * d

        gau_mats = 3 * d * e + d * s
        gau_aff = 4 * s
        layer_norms = 2 * d if self.hybrid_norm else d
        per_layer = gau_mats + gau_aff + layer_norms

        transformer = self.num_layers * per_layer + d
        if self.input_embedding_norm:
            transformer += d

        lm_head = 0 if self.tie_word_embeddings else token_embedding
        return transformer + token_embedding + lm_head


class GatedAttentionUnit(eqx.Module):
    """Quadratic GAU-alpha unit with SiLU activations, per-dim Q/K affine, RoPE, and ``gau_num_heads`` heads."""

    config: GauQwen3Config = eqx.field(static=True)
    w_u: hnn.Linear
    w_v: hnn.Linear
    w_z: hnn.Linear
    w_o: hnn.Linear
    gamma_q: NamedArray
    beta_q: NamedArray
    gamma_k: NamedArray
    beta_k: NamedArray
    rot_embs: RotaryEmbeddings
    act: Callable = eqx.field(static=True)

    @staticmethod
    def init(config: GauQwen3Config, *, key) -> GatedAttentionUnit:
        k_u, k_v, k_z, k_o = jrandom.split(key, 4)
        w_u = hnn.Linear.init(In=config.Embed, Out=config.GauHidden, key=k_u, use_bias=False, out_first=True)
        w_v = hnn.Linear.init(In=config.Embed, Out=config.GauHidden, key=k_v, use_bias=False, out_first=True)
        w_z = hnn.Linear.init(In=config.Embed, Out=config.GauKey, key=k_z, use_bias=False, out_first=True)
        w_o = hnn.Linear.init(In=config.GauHidden, Out=config.Embed, key=k_o, use_bias=False, out_first=True)
        gamma_q = hax.ones(config.GauKey, dtype=jnp.float32)
        beta_q = hax.zeros(config.GauKey, dtype=jnp.float32)
        gamma_k = hax.ones(config.GauKey, dtype=jnp.float32)
        beta_k = hax.zeros(config.GauKey, dtype=jnp.float32)
        rot_embs = config.rope.build(config.GauKeyHead)
        act = config.activation_function.to_fn()
        return GatedAttentionUnit(
            config=config,
            w_u=w_u,
            w_v=w_v,
            w_z=w_z,
            w_o=w_o,
            gamma_q=gamma_q,
            beta_q=beta_q,
            gamma_k=gamma_k,
            beta_k=beta_k,
            rot_embs=rot_embs,
            act=act,
        )

    @named_call
    def __call__(
        self,
        x: NamedArray,
        mask: NamedArray | AttentionMask | None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> NamedArray:
        k_u, k_v, k_z, k_o = maybe_rng_split(key, 4)
        u = self.act(self.w_u(x, key=k_u))
        v = self.act(self.w_v(x, key=k_v))
        z = self.act(self.w_z(x, key=k_z))

        q = z * self.gamma_q.astype(z.dtype) + self.beta_q.astype(z.dtype)
        k = z * self.gamma_k.astype(z.dtype) + self.beta_k.astype(z.dtype)

        cfg = self.config
        KeyHead, ValHead = cfg.GauKeyHead, cfg.GauValHead
        if cfg.gau_num_heads > 1:
            # Head-major split: head j holds dims [j * s/h, (j + 1) * s/h) of Q/K and [j * e/h, (j + 1) * e/h) of V.
            q = q.unflatten_axis(cfg.GauKey, (cfg.GauHead, KeyHead))
            k = k.unflatten_axis(cfg.GauKey, (cfg.GauHead, KeyHead))
            v = v.unflatten_axis(cfg.GauHidden, (cfg.GauHead, ValHead))

        Pos = x.resolve_axis("position")
        if pos_ids is None:
            pos_ids = hax.arange(Pos)
        q = self.rot_embs(q, pos_ids).astype(q.dtype)
        k = self.rot_embs(k, pos_ids).astype(k.dtype)
        prefix = gau_causal_prefix_length(Pos, mask)
        KPos = Pos.alias("key_position")
        k = k.rename({Pos: KPos})
        v = v.rename({Pos: KPos})

        if cfg.gau_attn_fn == "relu2":
            # Original GAU: A_ij = relu(q_i . k_j / sqrt(s))^2 / m_i over the m_i keys query i sees.
            q = (q.astype(jnp.float32) / math.sqrt(KeyHead.size)).astype(q.dtype)
            av = gau_relu2_attention(Pos, KPos, KeyHead, ValHead, q, k, v, mask=mask, block_size=cfg.gau_attn_block_size)
            av = (av.astype(jnp.float32) / prefix.astype(jnp.float32)).astype(av.dtype)
            if cfg.gau_num_heads > 1:
                av = hax.flatten_axes(av, (cfg.GauHead, ValHead), cfg.GauHidden)
            return self.w_o(u * av, key=k_o)

        scale = gau_query_scale(prefix, cfg.gau_log_scale_base, KeyHead.size)
        q = (q.astype(jnp.float32) * scale).astype(q.dtype)

        av = gau_dot_product_attention(
            Pos,
            KPos,
            KeyHead,
            ValHead,
            q,
            k,
            v,
            mask=mask,
            block_size=cfg.gau_attn_block_size,
            impl=cfg.gau_attn_impl,
            vsplit_chunk=cfg.gau_vsplit_chunk,
            max_segments=cfg.gau_max_segments,
            cudnn_own_vjp=cfg.gau_cudnn_own_vjp,
        )
        if cfg.gau_num_heads > 1:
            av = hax.flatten_axes(av, (cfg.GauHead, ValHead), cfg.GauHidden)
        return self.w_o(u * av, key=k_o)


class GauDecoderLayer(eqx.Module):
    """Single GAU layer with the same RMSNorm type and hybrid pre/post-norm placement as baseline sublayers."""

    config: GauQwen3Config = eqx.field(static=True)
    gau: GatedAttentionUnit
    input_layernorm: hnn.RmsNorm
    post_gau_layernorm: hnn.RmsNorm | None = None

    @staticmethod
    def init(config: GauQwen3Config, *, key) -> GauDecoderLayer:
        gau = GatedAttentionUnit.init(config, key=key)
        ln_in = config.mk_LayerNorm(config.Embed)
        ln_post = config.mk_LayerNorm(config.Embed) if config.hybrid_norm else None
        return GauDecoderLayer(config=config, gau=gau, input_layernorm=ln_in, post_gau_layernorm=ln_post)

    @named_call
    def __call__(
        self,
        x: NamedArray,
        mask: NamedArray | AttentionMask | None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> NamedArray:
        residual = x
        x = self.input_layernorm(x)
        gau_out = _checkpoint_name(self.gau(x, mask=mask, key=key, pos_ids=pos_ids), "attn_out")
        if self.post_gau_layernorm is not None:
            gau_out = self.post_gau_layernorm(gau_out)
        return residual + gau_out


class GauTransformer(LlamaTransformer):
    config: GauQwen3Config = eqx.field(static=True)  # pyrefly: ignore[bad-override]
    layers: BlockFoldable[GauDecoderLayer]  # pyrefly: ignore[bad-override]
    norm: hnn.RmsNorm

    @staticmethod
    def init(config: GauQwen3Config, *, key) -> GauTransformer:  # pyrefly: ignore[bad-override]
        S = Stacked if config.scan_layers else BlockSeq
        layers = S.init(config.Layers, GauDecoderLayer, gradient_checkpointing=config.gradient_checkpointing)(
            config,
            key=shaped_rng_split(key, config.num_layers),
        )
        ln_f = config.mk_LayerNorm(config.Embed)
        return GauTransformer(config, layers, ln_f)


class GauQwen3LMHeadModel(Qwen3LMHeadModel):
    @classmethod
    def init(cls, Vocab: Axis, config: GauQwen3Config, *, key) -> GauQwen3LMHeadModel:  # type: ignore[override]
        k_t, k_emb = jrandom.split(key, 2)
        transformer = GauTransformer.init(config, key=k_t)
        embeddings = LlamaEmbedding.init(Vocab, config, key=k_emb)
        if config.tie_word_embeddings:
            lm_head = None
        else:
            lm_head = hnn.Linear.init(In=config.Embed, Out=Vocab, key=k_emb, use_bias=False, out_first=True)
        return cls(transformer, embeddings, lm_head)
