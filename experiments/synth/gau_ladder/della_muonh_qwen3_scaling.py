# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Kaiyue Wen's ``muonh_qwen3_scaling`` speedrun baselines on Della 4xH100.

Reproduces the released Qwen3 (LLaMA-geometry-matched) MuonH runs at 130m, 300m, 520m and 1_2b (W&B
``marin-community/marin`` ``qwen3_<size>_muonh_4096_*``, 2025-10-12, 64 TPU devices). Shapes, batch, steps and
optimizer values are transcribed from those runs' logged configs. Current main matches their training math except
for two defaults set explicitly here: the Newton-Schulz coefficients (main switched to per-iteration quintic
coefficients in 2026-01) and the data order (the originals used a full linear permutation with data seed 42; main
defaults to a Feistel block shuffle). Paloma is tokenized with the training tokenizer, as in the originals.
SMOKE_STEPS turns a run into a short smoke test with its own run id and output, evaluating one batch at the end.
VARIANT=fbt swaps the model for the full-bandwidth transformer (experiments.references.full_bandwidth_qwen3, two
fixed passes) with everything else unchanged; its run ids end in ``-fbt2``. VARIANT=twin | sr | twinsr add the non-NTP
auxiliary objectives of experiments.references.objective_qwen3 (Twin-Networks state matching, successor-representation
TD head); run ids end in ``-twin<w>`` / ``-sr<gamma>w<w>``. VARIANT=ss trains with the sampled softmax of
experiments.references.sampled_softmax_qwen3 (per-device candidate sets, full softmax at the end, full-softmax eval);
SS_SCHEDULE sets its stages and the run id ends in ``-ss<P/1024>k<fraction>...``. VARIANT=ov is the Over-Tokenized
Transformer's over-encoding + over-decoding (experiments.references.over_vocab_qwen3: hashed 2-/3-gram input embeddings,
OV_M rows per table; a 2-gram output vocabulary in the paper's product decomposition, weight OV_OD_W); VARIANT=ovss adds
the sampled softmax to both output heads; VARIANT=ovgramss is ovgram with the sampled softmax on its main head.

    SIZE=130m python -m experiments.references.della_muonh_qwen3_scaling        # DRY_RUN=1 prints the plan
"""

import dataclasses
import json
import os
from datetime import timedelta

# 1_2b OV on 8 GPUs dies under XLA's default BFC allocator: ~27 GiB of persistent state plus one contiguous 25-30 GiB
# temp buffer per step, and a long-lived small block lands beside the temp until no contiguous block is left (ovss at
# step ~120 every time, ov at ~1,290). scripts/della/ov_alloc_diag.sbatch (job 14824921, 1.2B ovss, 300 steps): BFC
# OOMs at step 119; cuda_async with a preallocated pool runs through at +1.4% step time in the first stage (+4% over
# the run); cuda_async without preallocation +30%; vmm +17%. So unless the job set an allocator itself, 1_2b OV uses
# cuda_async with a pool sized to its temp (ov 30.2 GiB -> 0.8, ovss 25.1 GiB -> 0.75). It must run before JAX
# initialises its backend, which reads these variables once.
if os.environ.get("VARIANT") in ("ov", "ovss", "ovfocal", "ovgram", "ovgram3", "ovgramss") and os.environ.get("SIZE") == "1_2b" and "XLA_PYTHON_CLIENT_ALLOCATOR" not in os.environ:
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "cuda_async"
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = {"ov": "0.8", "ovss": "0.75", "ovfocal": "0.8", "ovgram": "0.75", "ovgram3": "0.7", "ovgramss": "0.7"}[os.environ["VARIANT"]]
    print(f"1_2b OV allocator: cuda_async, memory fraction {os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION']}", flush=True)

import jmp
from fray.cluster import ResourceConfig
from haliax.nn.scan import ScanCheckpointPolicy
from haliax.partitioning import ResourceAxis
from haliax.quantization import QuantizationConfig
from levanter.optim.model_averaging import EmaModelAveragingConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.layers.attention import AttentionBackend
from levanter.layers.rotary import DefaultRotaryEmbeddingsConfig
from levanter.main import train_lm
from levanter.models.qwen import Qwen3Config
from levanter.optim.muonh import MuonHConfig
from levanter.optim.muon import MuonConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from levanter.callbacks.profiler import ProfilerConfig, XprofUploadConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.lazy import ArtifactStep, StepContext, lower, run
from marin.execution.remote import remote
from marin.experiment.data import mixture
from marin.training import training as _training
from marin.training.training import LevanterCheckpoint, TrainLmOnPodConfig, resolve_training_env, run_levanter_train_lm

from experiments.datasets.paloma import paloma_datasets
from experiments.datasets.prebuilt_caches import fineweb_edu_10B_dataset
from experiments.marin_tokenizer import marin_tokenizer
from experiments.references.ffn_as_attn_qwen3 import FfnAsAttnQwen3Config
from experiments.references.gau_qwen3 import GauQwen3Config
from experiments.references.mhgau_qwen3 import MhGauQwen3Config
from experiments.references.full_bandwidth_qwen3 import FullBandwidthQwen3Config
from experiments.references.objective_qwen3 import ObjectiveQwen3Config
from experiments.references.composed_vocab_qwen3 import ComposedVocabQwen3Config
from experiments.references.freeze_rows_muonh import FreezeRowsMuonHConfig
from experiments.references.dropout_qwen3 import InputNoiseQwen3Config, ResidualDropoutQwen3Config
from experiments.references.hnet_freeze_muonh import FreezeChunkerMuonHConfig
from experiments.references.hnet_qwen3 import HNetQwen3Config, HNetRoute
from experiments.references.unismooth_qwen3 import UniSmoothQwen3Config
from experiments.references.selfkd_qwen3 import SelfKDMuonHConfig, SelfKDQwen3Config
from experiments.references.cvd_flood_qwen3 import CvdFloodQwen3Config
from experiments.references.flood_qwen3 import FloodQwen3Config, flood_levels
from experiments.references.lazy_embed_muonh import LazyEmbedMuonHConfig
from experiments.references.embed_wd_muonh import EmbedWDMuonHConfig
from experiments.references.lr_mult_muonh import LrMultMuonHConfig
from experiments.references.decay_to_pieces_muonh import DecayToPiecesMuonHConfig
from experiments.references.table_variants_qwen3 import (ComposedBothResidualQwen3Config, ComposedDropoutQwen3Config, ComposedResidualQwen3Config, FrozenOutQwen3Config,
                                                         LowRankQwen3Config, RareTargetMaskQwen3Config)
from experiments.references.focal_qwen3 import FocalQwen3Config
from experiments.references.over_vocab_qwen3 import ROWS as OV_ROWS
from experiments.references.over_vocab_qwen3 import OverVocabQwen3Config
from experiments.references.sampled_softmax_qwen3 import SampledSoftmaxQwen3Config

# With a local MARIN_PREFIX the temporary checkpoint base comes back as a file:// URL, which the tensorstore
# writer treats as a relative path (arrays land in <cwd>/file:/...), so resume finds only metadata.json.
_temp_ckpt_base = _training.temporary_checkpoint_base_path
_training.temporary_checkpoint_base_path = lambda output_path: _temp_ckpt_base(output_path).removeprefix("file://")

if "della-proxy" in os.environ.get("https_proxy", ""):
    # Della's compute-node proxy passes api.wandb.ai but not storage.googleapis.com: file/artifact uploads
    # (levanter logs requirements.txt as an artifact) hang run.finish(). Metrics still stream.
    os.environ.update(WANDB_IGNORE_GLOBS="*", WANDB_DISABLE_CODE="true", WANDB_CONSOLE="off", WANDB_X_DISABLE_META="true")
    import wandb.sdk.wandb_run

    wandb.sdk.wandb_run.Run.log_artifact = lambda self, *args, **kwargs: None

# On GPU the fused cross-entropy sweeps 7 block-size candidates on a cache miss, and here the result cannot be cached
# (its kernel jaxpr is unavailable), so every run and resume segment re-sweeps: ~10 min at 1_2b before the first step.
# Block sizes only change tiling, not the loss, so use the inferred sizes.
os.environ.setdefault("LEVANTER_PALLAS_CE_AUTOTUNE_ON_MISS", "0")

VERSION = "2026.09.13"
# NUM_GPUS (default 4, the baselines' count) and PDP (sequences per device per microbatch) change only the data-parallel
# layout, not the training math: the global batch is fixed, so fewer sequences per microbatch means more gradient
# accumulation. Used by OV at 520m/1_2b, whose hashed n-gram tables need the memory. Run ids carry della{NUM_GPUS}x.
NUM_GPUS = int(os.environ.get("NUM_GPUS", "4"))
PDP = int(os.environ["PDP"]) if os.environ.get("PDP") else None
# SEQ_LEN / BATCH override the sequence length (default 4096) and sequences per step (default the size's); the step count
# scales so a run reads the same tokens (vocabulary Q6: a 3072-token window holds about the bytes of 4096 8K tokens;
# Q7: batch 96 gives 128K about the 8K run's step count). Run tags -sl<SEQ_LEN>, -b<BATCH>.
SEQ_LEN = int(os.environ.get("SEQ_LEN", "4096"))
# JAX flash attention tiles the sequence in 1024-token blocks; the Q12 character windows (owner popup 2026-10-22, SEQ_LEN = 4096
# x token ratio rounded to 128, e.g. 4480) are not multiples of 1024 (w32-w34 smoke: "q axis size 4480 is not a multiple of
# 1024", 2026-10-23), so such a window takes the largest block <= 1024 that divides it and is a multiple of 16 (speed,
# owner 2026-10-25 "应上尽上": 4224 -> 704, 4480 -> 896, 4992 -> 832, 5504 -> 688; the power-of-two rule before fell to 128,
# about 40% of the charwin step). Same attention up to summation order, no run tag.
FLASH_BLOCK = None if SEQ_LEN % 1024 == 0 else next((b for b in range(1024, 15, -16) if SEQ_LEN % b == 0), None)
if SEQ_LEN % 1024 and FLASH_BLOCK is None:
    raise ValueError(f"SEQ_LEN={SEQ_LEN}: a multiple of 16 for the flash-attention blocks")
# REMAT: per-layer gradient checkpointing. "full" (default until 2026-10-26) saves only the layer carry, so
# the backward pass re-runs each layer's whole forward, flash-attention while-loops included. "flash" (the default
# since 2026-10-26) also saves the attention output and logsumexp (named flash_o / flash_ell in levanter flash_attention.py and
# in the FA4 forward, _fa4_cute_backend.py), so the backward pass re-runs norms, projections and the MLP but not the
# attention forward. Same math (bf16 rounding differs); ~+2.5 GiB per device at 300m. H100 at 300m 128K: -14% under
# JAX flash (w203), -3.7% under FA4 (w253, 2 GPUs: 1402 -> 1350 ms), loss within bf16 noise. Speed only: no run tag, so
# a resumed segment keeps its run id; W&B tag remat-flash.
# "none" (speed, 2026-10-25): no per-layer checkpointing; the backward pass reuses every saved forward value. Does not fit
# at 300m: 179 GiB per device at 32 sequences x 4096 (H100 w212, 2026-10-26).
# "dots" (speed, 2026-10-26): each layer saves its carry and every matmul output with no batch dimension (the q/k/v/o
# projections and the MLP matmuls, not attention's batched dots), so the backward pass recomputes only the cheap
# elementwise ops (norms, rotary, activations) and the attention forward. Same math up to bf16 rounding; about 20 KB per
# token per layer more memory (~31 GiB at 300m, 32 x 4096 per device). H100 w248 under FA4: -2.5% (the saved outputs cost
# ~40 ms of layer-scan copies per 2-GPU step). "fdots" (speed, 2026-10-26): dots plus the attention output and logsumexp,
# so the backward pass recomputes no matmul and no attention forward: on top of flash -3.3% at 4096 (w265: 1233 -> 1192
# ms) and -3.6% at 5504 (w274: 1276 -> 1230 ms), loss within bf16 noise. It was the default at 130m/300m for half an hour
# on 2026-10-26 and is not any more: the first production run with it (w160, 300m 8K) ran out of memory 14 min in, the
# train step asking for one 40 GiB block after an eval and checkpoint (the 60-step A/Bs never ran a step after an eval).
# "fproj" (speed, 2026-10-26): flash plus the attention projections' outputs (q, k, v, o), so the backward pass
# recomputes the MLP matmuls but no projection; ~10 GB more than flash at 300m (32 x 4096 per device) against fdots'
# ~29 GB. Under the async host loop the next step's buffers are allocated while the running step's are held, and
# fdots' 37 GiB twice does not fit (w324); fproj's does. It gained nothing (w329, w330): fdots' gain is the MLP recompute.
# "fgate" / "fmlp" (speed, 2026-10-26): flash plus the MLP's gate output (~8.5 GB at 300m), or its gate and up outputs
# (~17 GB), named mlp_gate / mlp_up in LlamaMlp (one interleaved mlp_gu under LEVANTER_SWIGLU_FUSED), so the backward pass recomputes one or none of the MLP's two input
# matmuls. With the async host loop and the f32 embedding gradient, 4 H100s, 300m, full evaluations and checkpoints every
# 20 steps (median ms per step): 128K flash 516, fgate 511, fmlp 505 (w339); 8K 399, 392, 386 (w340); at SEQ_LEN 5504
# fgate 522 against 530 and fmlp out of memory (w341). Default since the owner popup of 2026-10-26: at 300m fmlp up to
# SEQ_LEN 4096 and fgate above it; other sizes keep flash.
# "fmlpo" / "fmlpoa" (speed test, 2026-10-26): fmlp plus the MLP output (mlp_out), or plus the MLP and attention outputs
# (attn_out), the inputs of hybrid_norm's post-norms: without them the backward pass recomputes the down projection (and
# the product feeding it) and the attention output projection to give those norms their inputs (profile w350: the down
# GEMM 8.8 ms and the product 8.5 ms of the 128K step); ~2.4 GB per name at 300m (32 x 4096 per device).
# Default since the owner popup of 2026-10-26 ~19:15 ("全部设为默认，不重跑"): fmlpo up to SEQ_LEN 4096 (fmlp plus the MLP output,
# with LEVANTER_SWIGLU_VJP in speed_env.sh), fgate above it; fmlpo fits beside the async loop at 128K and 8K past full
# evaluations and checkpoints (fmlpoa, its superset, w435/w436), and one GPU gave fmlpo and fmlpoa the same step time (w433).
REMAT = os.environ.get("REMAT", ("fmlpo" if SEQ_LEN <= 4096 else "fgate") if os.environ.get("SIZE", "130m") == "300m" else "flash")
if REMAT not in ("full", "flash", "none", "dots", "fdots", "fproj", "fgate", "fmlp", "fmlpo", "fmlpoa"):
    raise ValueError(f"REMAT={REMAT}: full | flash | none | dots | fdots | fproj | fgate | fmlp | fmlpo | fmlpoa")
# LEVANTER_SWIGLU_FUSED (speed, owner popup 2026-10-27 ~00:00 "设为默认，不重跑"): LlamaMlp's SwiGLU as two Mosaic GPU kernels
# (levanter kernels/pallas/swiglu_mgpu.py: gate, up and their product in one GEMM; the backward d_h GEMM with the SwiGLU
# backward in its epilogue), on by default exactly where the remat policy saves its mlp_gu and mlp_out (fmlpo, fmlpoa:
# 300m up to SEQ_LEN 4096); under any other policy the backward pass would run the forward kernel again. 4 H100s, 120 steps
# with full evals and checkpoints: 128K 459 -> 440 ms per step (w474), 8K 336 -> 319 (w475); loss within noise; more
# precise against f32 (rms error 4.5-4.9e-3 -> 3.4-3.5e-3, w477), not bitwise: runs that start after 2026-10-27 ~00:20 are
# not bitwise comparable to earlier ones. LEVANTER_SWIGLU_FUSED=0 turns it off.
if REMAT in ("fmlpo", "fmlpoa"):
    os.environ.setdefault("LEVANTER_SWIGLU_FUSED", "1")


class _DotsCheckpointPolicy(ScanCheckpointPolicy):
    """REMAT=dots: save the layer carry and the matmul outputs with no batch dimension; recompute the rest. REMAT=fdots also
    saves the names in save_block_internals (the attention output and logsumexp, as REMAT=flash does)."""

    def _to_jax_policy(self, carry_name: str, input_name: str):
        import jax
        return jax.checkpoint_policies.save_from_both_policies(
            jax.checkpoint_policies.save_only_these_names(carry_name, *(self.save_block_internals or ())),
            jax.checkpoint_policies.dots_with_no_batch_dims_saveable)


@dataclasses.dataclass(frozen=True)
class _ProjCheckpointPolicy(ScanCheckpointPolicy):
    """REMAT=fproj: REMAT=flash plus the outputs of the matmuls with no batch dimension that have no operand with the MLP
    axis (size mlp_dim): the attention projections, not the MLP's gate, up and down."""

    mlp_dim: int = 0

    def _to_jax_policy(self, carry_name: str, input_name: str):
        import jax
        from jax._src.lax import lax as lax_internal

        mlp_dim = self.mlp_dim

        def projection_dots(prim, *avals, **params):
            if prim is not lax_internal.dot_general_p:
                return False
            (_, _), (lhs_batch, _) = params["dimension_numbers"]
            return not lhs_batch and all(mlp_dim not in a.shape for a in avals)

        return jax.checkpoint_policies.save_from_both_policies(
            jax.checkpoint_policies.save_only_these_names(carry_name, *(self.save_block_internals or ())),
            projection_dots)
# PROFILE=<start>:<steps> (speed, 2026-10-25): a JAX profiler trace of that many train steps from that step, kept locally under
# logs/<run id>/profiler (perfetto trace too). Off by default; changes nothing else.
PROFILE = os.environ.get("PROFILE", "")
# ATTN_BACKEND=fa4 (speed candidate, 2026-10-24): attention through levanter's grug FA4/CuTe segmented kernel
# (AttentionBackend.FA4_CUTE) in place of the pure-JAX flash loop. Same mask (causal + same document), fp32 softmax
# statistics, no block size. Speed only: no run tag, so a resumed segment keeps its run id; W&B tag fa4_cute or jax_flash.
# ATTN_BACKEND=fa4thd (speed, 2026-10-26): the same attention through upstream FA4's varlen kernels, one sequence per packed
# document (AttentionBackend.FA4_THD); on H100 at head_dim 64 these are native wgmma/TMA kernels (w283: 3.94 ms forward +
# backward per layer against 7.41 ms for the segmented kernel, errors against fp32 equal). Training runs them (at most 10
# documents per row; fineweb-edu rows hold <= 17, 32 rows 163 +- 14); evaluation (no gradient) runs the segmented kernel,
# exact for any document count (Paloma rows hold up to ~290). H100 at 300m: -8.3% at 4096 (w291, eval finite), -15.4% at
# 5504 (w285), loss within bf16 noise. The default at 130m/300m since 2026-10-26 (one query head per KV head, head_dim
# 64); larger sizes keep fa4 (their GQA at head_dim 64 is not checked on this path). Speed only: no run tag; W&B tag fa4_thd.
ATTN_BACKEND = os.environ.get("ATTN_BACKEND", "fa4thd" if os.environ.get("SIZE", "130m") in ("130m", "300m", "l6d320", "l6d768") else "fa4")   # fa4 = segmented FA4/CuTe (w203/w204); jax_flash = the old path
if ATTN_BACKEND not in ("jax_flash", "fa4", "fa4thd"):
    raise ValueError(f"ATTN_BACKEND={ATTN_BACKEND!r}: jax_flash | fa4 | fa4thd")
BATCH = int(os.environ.get("BATCH", "0"))
SMOKE_STEPS = int(os.environ.get("SMOKE_STEPS", "0"))
# SMOKE_EVAL_EVERY / SMOKE_CKPT_SECONDS (speed checks, 2026-10-26): a smoke that also evaluates every that many steps and
# saves its temporary checkpoint every that many seconds, so train steps run after an eval and a checkpoint (w160: a
# change that passed a 60-step smoke ran out of memory after its first eval). Smoke runs only; 0 = off.
SMOKE_EVAL_EVERY = int(os.environ.get("SMOKE_EVAL_EVERY", "0"))
SMOKE_CKPT_SECONDS = int(os.environ.get("SMOKE_CKPT_SECONDS", "0"))
# SMOKE_FULL_EVAL=1: the smoke's evaluations run every Paloma batch, as a real run's do (by default a smoke evaluates one
# batch), so a memory check sees the real eval's allocations.
SMOKE_FULL_EVAL = os.environ.get("SMOKE_FULL_EVAL", "0") == "1"
# EVAL_EVERY: steps between Paloma evaluations at the base schedule (TPP 20, Marin tokenizer); longer schedules scale it
# as below. 2000 since 2026-10-27 (owner popup, infra goal: 12 evaluations were 4.4% of a 128K run; 1000 before).
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "2000"))
VARIANT = os.environ.get("VARIANT", "baseline")  # baseline | fbt | ss | twin | sr | twinsr
DEVICE_TAG = os.environ.get("DEVICE_TAG", "h100")  # run ids carry the GPU type so an A100 copy is a separate run
# PRECISION=fp8 quantizes every Linear to FP8 (delayed scaling, E4M3 forward / E5M2 gradients); H100 only.
PRECISION = os.environ.get("PRECISION", "bf16")  # bf16 | fp8
FEEDBACK_PASSES = 2
# FBT ablations (each is one change from the fixed-two-pass FBT run): FBT_NOISE=0 drops the jitter noise, TIE=1 ties
# the embedding and LM head (paper recipe; also applies to a baseline run), FBT_RESIDUAL=1 uses the residual form with
# a zero-initialised scalar gate. INIT_FROM=<levanter checkpoint dir> continues pretraining from another run's
# checkpoint (full-state restore: step, optimizer state, data position; leaves the checkpoint lacks, such as the FBT
# parameters, keep their fresh init) with TOTAL_STEPS as the new schedule length; CPT_TAG names the run.
FBT_NOISE = float(os.environ.get("FBT_NOISE", "0.02"))
TIE = os.environ.get("TIE", "0") == "1"
# FFN_AS_ATTN=1: replace every FFN (MLP) sublayer with a second identical-config Attention sublayer (attn -> attn);
# fresh parameters, same heads/head_dim/qk_norm/RoPE/hybrid_norm/residuals; tag -ffnattn; VARIANT=baseline only.
FFN_AS_ATTN = os.environ.get("FFN_AS_ATTN", "0") == "1"
# ARCH=gau: replace each baseline (Attention + FFN) block with two single-head quadratic GAU-alpha layers
# (num_layers = 2 * baseline_layers, e = GAU_EXP * d, s = 128, SiLU, RoPE, hybrid RMSNorm, per-query causal softmax
# scale max(1, log_512(m)) / sqrt(s) with m the number of keys the query sees); tag -gau (plus -e<GAU_EXP>d when
# GAU_EXP != 2); VARIANT=baseline only. GAU_HIDDEN_DIM=<e> sets the exact value/gate width instead of GAU_EXP * d
# (tag -h<e>). Unset keeps the default path byte-identical.
ARCH = os.environ.get("ARCH", "")
GAU_EXP = int(os.environ.get("GAU_EXP", "2"))
GAU_HIDDEN_DIM = int(os.environ["GAU_HIDDEN_DIM"]) if os.environ.get("GAU_HIDDEN_DIM") else None
if ARCH not in ("", "gau", "mhgau"):
    raise ValueError(f"ARCH={ARCH!r}: empty (default Qwen3), 'gau' or 'mhgau'")
# ARCH=mhgau (owner 2026-11-28, the nanotb leader nanotb-03/exp01 at 4096 tokens; experiments.references.mhgau_qwen3): each
# baseline (Attention + FFN) block becomes two MH-GAU layers, O = W_o(silu(x W_u) * MHA(x)) with MHGAU_HEADS (default 16)
# heads of MHGAU_HEAD_DIM (64), separate W_q / W_k with per-head RMSNorm, RoPE, linear V, full causal softmax attention on
# the size's attention backend, hybrid RMSNorm, no FFN. Tag -mhgau<heads>x<head_dim>; VARIANT=baseline only.
MHGAU_HEADS = int(os.environ.get("MHGAU_HEADS", "16"))
MHGAU_HEAD_DIM = int(os.environ.get("MHGAU_HEAD_DIM", "64"))
# MHGAU_LAYERS (gau-ladder, owner 2026-11-29): the number of MH-GAU layers instead of 2 x the size's layers (the 300m
# ladder point keeps 12 layers and matches parameters by heads). Tag -l<n> when set.
MHGAU_LAYERS = int(os.environ["MHGAU_LAYERS"]) if os.environ.get("MHGAU_LAYERS") else None
if ("MHGAU_HEADS" in os.environ or "MHGAU_HEAD_DIM" in os.environ or MHGAU_LAYERS is not None) and ARCH != "mhgau":
    raise ValueError("MHGAU_HEADS / MHGAU_HEAD_DIM / MHGAU_LAYERS require ARCH=mhgau")
if GAU_EXP <= 0:
    raise ValueError(f"GAU_EXP={GAU_EXP}: must be positive")
if GAU_EXP != 2 and ARCH != "gau":
    raise ValueError("GAU_EXP requires ARCH=gau")
if GAU_HIDDEN_DIM is not None and (ARCH != "gau" or GAU_HIDDEN_DIM <= 0 or GAU_EXP != 2):
    raise ValueError(f"GAU_HIDDEN_DIM={GAU_HIDDEN_DIM}: needs ARCH=gau, a positive width, and no GAU_EXP")
# GAU_HEADS=h (owner 2026-11-27): multi-head GAU with the same parameters; Q/K (s=128) and V (e) split head-major into h
# heads of s/h and e/h, each with its own RoPE and causal softmax at scale max(1, log_512(m)) / sqrt(s/h). Tag -mh<h>;
# unset or 1 keeps the single-head unit.
GAU_HEADS = int(os.environ.get("GAU_HEADS", "1"))
if GAU_HEADS != 1 and (ARCH != "gau" or GAU_HEADS < 1):
    raise ValueError(f"GAU_HEADS={GAU_HEADS}: needs ARCH=gau and h >= 1")
# GAU_ATTN_IMPL=cudnn (owner 2026-11-27: 「把 V 切成 10 块，每块 128 维」): cuDNN flash attention with V zero-padded and
# split into heads of GAU_VSPLIT (default 128) dims; Q/K repeated per head. Same math as the default custom kernel
# ("flash"), so no run-id tag; W&B tag gau-attn-cudnn<chunk>. GAU_MAX_DOCS: packed documents per row (default 8; cuDNN's backward workspace grows with it).
GAU_ATTN_IMPL = os.environ.get("GAU_ATTN_IMPL", "flash")
GAU_VSPLIT = int(os.environ.get("GAU_VSPLIT", "128"))
GAU_MAX_DOCS = int(os.environ.get("GAU_MAX_DOCS", "8"))
# GAU_ATTN_FN=relu2 (owner 2026-11-27: 「为什么不先做GAU原文的版本」): the original GAU attention of Hua et al. 2022,
# A_ij = relu(q_i . k_j / sqrt(s))^2 / m_i (m_i = keys query i sees in its document), in place of GAU-alpha's softmax with
# the max(1, log_512 m) / sqrt(s) scale. Everything else stays (e, s, RoPE, norms). Tag -relu2.
GAU_ATTN_FN = os.environ.get("GAU_ATTN_FN", "softmax")
if GAU_ATTN_FN != "softmax" and ARCH != "gau":
    raise ValueError("GAU_ATTN_FN requires ARCH=gau")
GAU_CUDNN_OWN_VJP = os.environ.get("GAU_CUDNN_OWN_VJP", "0") == "1"  # residuals = unexpanded q, k, v; one extra forward
if GAU_ATTN_IMPL != "flash" and ARCH != "gau":
    raise ValueError("GAU_ATTN_IMPL requires ARCH=gau")
# LOSS_MASK=tool (owner 2026-11-27, ablation): no loss on tokens inside user turns of the chat-form agent corpora (tool
# outputs and human prompts); they stay in the context. Applied in GrugLmExample.causal, so the in-training held-out loss of
# such a run is over the other tokens only. Tag -lmtool. Roles come from the Llama-3 chat headers in the token ids:
# <|start_header_id|> role <|end_header_id|> content <|eot_id|>; a window that starts inside a turn takes the role opposite
# to its first header (turns alternate after merging); a window with no header counts as a user turn.
LOSS_MASK = os.environ.get("LOSS_MASK", "")
if LOSS_MASK not in ("", "tool"):
    raise ValueError(f"LOSS_MASK={LOSS_MASK}: '' | tool")
_SH, _ROLE_USER, _ROLE_ASSISTANT = 128006, 882, 78191


def _user_turn_loss_weight(tokens):
    """1.0 where the next token is outside a user turn, 0.0 where it is user-turn content or its <|eot_id|>."""
    import jax.numpy as jnp
    from jax import lax

    T = tokens.shape[0]
    idx = jnp.arange(T)
    is_sh = tokens == _SH
    h = lax.cummax(jnp.where(is_sh, idx, -1), axis=0)
    role = tokens[jnp.clip(h + 1, 0, T - 1)]
    in_user = (h >= 0) & (role == _ROLE_USER) & (idx >= h + 3)
    first = jnp.argmax(is_sh)
    # no header at all: the window lies inside one long turn, which in these corpora is a merged run of tool outputs
    lead_user = jnp.where(jnp.any(is_sh), tokens[jnp.clip(first + 1, 0, T - 1)] == _ROLE_ASSISTANT, True)
    in_user = jnp.where(h < 0, lead_user, in_user)
    return 1.0 - jnp.roll(in_user, -1).astype(jnp.float32)


def _model_output_loss_weight(tokens):
    """1.0 where the next token is assistant-turn content (after the header, up to and including its <|eot_id|>)."""
    import jax.numpy as jnp
    from jax import lax

    T = tokens.shape[0]
    idx = jnp.arange(T)
    is_sh = tokens == _SH
    h = lax.cummax(jnp.where(is_sh, idx, -1), axis=0)
    role = tokens[jnp.clip(h + 1, 0, T - 1)]
    in_asst = (h >= 0) & (role == _ROLE_ASSISTANT) & (idx >= h + 3)
    first = jnp.argmax(is_sh)
    # a window that starts inside a turn takes the role opposite to its first header; no header: a tool-output run
    lead_asst = jnp.any(is_sh) & (tokens[jnp.clip(first + 1, 0, T - 1)] == _ROLE_USER)
    in_asst = jnp.where(h < 0, lead_asst, in_asst)
    return jnp.roll(in_asst, -1).astype(jnp.float32)


# EVAL_LOSS=model (owner 2026-11-28: 「训练中的 held-out loss 也只算模型输出」): the validation loss counts only model
# output (assistant turns) of the chat-form agent corpora; every token keeps its full context. Default: model when an
# EVAL_SETS name starts with agenttraces_chat, else all. Training loss is unchanged (LOSS_MASK decides it).
EVAL_LOSS = os.environ.get("EVAL_LOSS", "model" if any(e.startswith("agenttraces_chat") for e in
                                                        [x.strip() for x in os.environ.get("EVAL_SETS", "").split(",")]) else "all")
if EVAL_LOSS not in ("all", "model"):
    raise ValueError(f"EVAL_LOSS={EVAL_LOSS}: all | model")
if EVAL_LOSS == "model":
    import dataclasses as _dc

    from levanter.data.text.datasets import LmDataConfig as _LmDataConfig

    _orig_val = _LmDataConfig._validation_datasets_unwrapped

    def _model_output_val(self, Pos):
        out = _orig_val(self, Pos)
        return {name: ds.map(lambda ex: _dc.replace(ex, loss_weight=ex.loss_weight * _model_output_loss_weight(ex.tokens)))
                for name, ds in out.items()}

    _LmDataConfig._validation_datasets_unwrapped = _model_output_val

if LOSS_MASK == "tool":
    from levanter.data.text.examples import GrugLmExample as _Grug

    _orig_causal = _Grug.causal

    def _masked_causal(tokens, *, loss_weight=None, **kw):
        w = _user_turn_loss_weight(tokens)
        return _orig_causal(tokens, loss_weight=w if loss_weight is None else loss_weight * w, **kw)

    _Grug.causal = staticmethod(_masked_causal)

# EVAL_SETS: comma-separated validation cache names under MARIN_PREFIX/synth/<name> (or absolute paths) that REPLACE
# Paloma as the sole validation sets (logged as eval/<name>/{loss,bpb}; supports caches under validation/ or train/).
# Unset / empty keeps the default Paloma validation sets byte-identical.
EVAL_SETS = [e.strip() for e in os.environ.get("EVAL_SETS", "").split(",") if e.strip()]
# ROPE_THETA (synth-agent-32k, owner 2026-11-27: 500000 for the 32K-token runs): the RoPE base of Qwen3 attention and of
# the GAU units (config.rope); tag -rt<theta>. Unset keeps the config default (10000) and the run id.
ROPE_THETA = float(os.environ["ROPE_THETA"]) if os.environ.get("ROPE_THETA") else None
if ROPE_THETA is not None and not ROPE_THETA > 0:
    raise ValueError(f"ROPE_THETA={ROPE_THETA}: a positive RoPE base")
FBT_RESIDUAL = os.environ.get("FBT_RESIDUAL", "0") == "1"
# Readout variants (all need FBT_RESIDUAL=1): FBT_LAYERWISE=1 adds per-layer aligned injection, FBT_INPUT=0 drops the
# input-level term (layerwise only), FBT_INPUT_LAYERS=k makes the input-level term read a softmax mix of the last k layers.
FBT_LAYERWISE = os.environ.get("FBT_LAYERWISE", "0") == "1"
FBT_INPUT = os.environ.get("FBT_INPUT", "1") == "1"
FBT_INPUT_LAYERS = int(os.environ.get("FBT_INPUT_LAYERS", "1"))
FBT_ALPHA_MULT = float(os.environ.get("FBT_ALPHA_MULT", "1"))  # Adam-invariant LR multiplier for the scalar gates
# Objective hill-climb (experiments.references.objective_qwen3): VARIANT=twin adds the Twin-Networks backward model and
# state-matching penalty (TWIN_W weight, TWIN_OFF offset), VARIANT=sr the successor-representation TD head (SR_W weight,
# SR_GAMMA discount), VARIANT=twinsr both. The forward model, data, batch, schedule and optimizer stay the baseline's.
OBJECTIVE_VARIANTS = ("twin", "sr", "twinsr", "pi", "eos", "ebm", "dn", "mtp", "swap")
TWIN_W = float(os.environ.get("TWIN_W", "0.1"))
TWIN_OFF = int(os.environ.get("TWIN_OFF", "2"))
SR_W = float(os.environ.get("SR_W", "0.1"))
SR_GAMMA = float(os.environ.get("SR_GAMMA", "0.9"))
# VARIANT=pi: predictive-information InfoNCE between h_t and h_{t+PI_K} (PI_W weight, PI_TAU temperature, PI_NEG negatives).
PI_W = float(os.environ.get("PI_W", "0.1"))
PI_K = int(os.environ.get("PI_K", "4"))
PI_TAU = float(os.environ.get("PI_TAU", "0.1"))
PI_NEG = int(os.environ.get("PI_NEG", "512"))
# VARIANT=eos: 13-way log2-binned cross-entropy on the distance to the current document's EOS (EOS_W weight).
EOS_W = float(os.environ.get("EOS_W", "0.1"))
# VARIANT=ebm: binary NCE between the clean prefix and a copy corrupted by the model's own next-token samples (EBM_W weight,
# EBM_RHO max per-sequence corruption rate); second trunk pass, scalar head on unit-RMS states.
EBM_W = float(os.environ.get("EBM_W", "0.1"))
EBM_RHO = float(os.environ.get("EBM_RHO", "0.5"))
# EBM_TEMP: sampling temperature of the corruption samples (tag -T{t} when != 1). DENOISE_W > 0 adds denoising NTP on the
# same corrupted copy (tag -dn{w}); VARIANT=dn runs denoising NTP alone (default weight 0.1), no energy head.
EBM_TEMP = float(os.environ.get("EBM_TEMP", "1"))
# EBM_STEPS=k > 1: the ebm/dn corruption is a k-step autoregressive rollout of the model's own continuation in aligned
# blocks of k instead of independent one-step draws (tag k{k} after the ebm/dn tag). 1 = the original one-step path.
EBM_STEPS = int(os.environ.get("EBM_STEPS", "1"))
DENOISE_W = float(os.environ.get("DENOISE_W", "0"))
# ADV_W > 0 (ebm only): REINFORCE on the sampler with the ebm head's score as reward, weight ADV_W (tag -adv{w}).
ADV_W = float(os.environ.get("ADV_W", "0"))
# VARIANT=mtp: multi-token prediction auxiliary (D x D projection + shared lm_head) predicting x_{t+MTP_K}, weight MTP_W.
MTP_W = float(os.environ.get("MTP_W", "0.1"))
MTP_K = int(os.environ.get("MTP_K", "2"))
# VARIANT=swap: real-text-wrong-context negatives -- SWAP_SPANS spans of length U(SWAP_MIN, SWAP_MAX) per sequence spliced in
# from the previous sequence in the batch; scalar head, binary NCE, second trunk pass (weight SWAP_W). Tag -sww{w}[n{spans}][l{min}-{max}].
SWAP_W = float(os.environ.get("SWAP_W", "0.1"))
SWAP_SPANS = int(os.environ.get("SWAP_SPANS", "1"))
SWAP_MIN = int(os.environ.get("SWAP_MIN", "16"))
SWAP_MAX = int(os.environ.get("SWAP_MAX", "128"))
# FREE_HEADS=1 (default): auxiliary heads are plain arrays in MuonH's adam group (norm free). FREE_HEADS=0 reproduces the
# 2026-09-18 pinned-head runs (hnn.Linear heads that MuonH keeps at their init norm). Run ids carry -fh when free.
FREE_HEADS = os.environ.get("FREE_HEADS", "1") == "1"
# AUX_LAYER=-1 (default): auxiliary heads read the final normed h. AUX_LAYER=k: they read the RMS-normalised residual
# stream after layer k, so the top layers / final norm / lm_head operating point stay NTP's alone (run tag -L{k}).
AUX_LAYER = int(os.environ.get("AUX_LAYER", "-1"))
# AUX_GATE="hi:lo" anneals the auxiliary weight on the NTP loss level: gate = clip((L_ntp - lo)/(hi - lo), 0, 1); empty = off.
# 130m baseline train loss: 4.0 ~ step 500, 3.6 ~ step 2400, 3.25 at the end. Run tag -g{hi}-{lo}.
AUX_GATE = os.environ.get("AUX_GATE", "")
AUX_GATE_HI, AUX_GATE_LO = (tuple(float(v) for v in AUX_GATE.split(":")) if AUX_GATE else (0.0, 0.0))
# SEED (default 0 = the baseline's): trainer init seed for seed replicates; data order stays data_seed=42. Run tag -s{SEED}.
SEED = int(os.environ.get("SEED", "0"))
# EMA_BETA > 0 keeps an exponential moving average of the weights (levanter ModelAveraging) and evaluates it alongside the
# raw weights (eval/ema/...). Training is untouched; this is an evaluation-noise reduction (Polyak 1992). Tag -ema{beta}.
EMA_BETA = float(os.environ.get("EMA_BETA", "0"))
# RUN_TAG appends a literal suffix to the run id ONLY (output path and W&B name); it changes nothing about training.
# Its purpose is determinism probes: two runs with the same SEED and different RUN_TAGs are the identical computation
# under two names, so their difference measures the hardware/compiler nondeterminism floor.
RUN_TAG = os.environ.get("RUN_TAG", "")
# VARIANT=ss: sampled softmax for the training loss (nanoGPT speedrun record #92). SS_SCHEDULE = comma-separated
# "fraction:P" stages: P candidate classes per device until that fraction of the steps, then the next stage; the full
# softmax runs from the last fraction on. The default is record #92's schedule as fractions of the vocabulary (P / V =
# 0.19, 0.29, 0.51 against its 0.20, 0.28, 0.49) and of training (0.57, 0.81, 0.93). MFU keeps the full-vocabulary FLOP
# count, so it reads as baseline-equivalent throughput.
SS_SCHEDULE = tuple((float(f), int(p)) for f, p in (st.split(":") for st in os.environ.get("SS_SCHEDULE", "0.57:24576,0.81:36864,0.93:65536").split(",")))
# VARIANT=ov | ovss: OE-12.8M + OD (n = 2) of arXiv 2501.16975 (n = 3, k from d_model / (n k) ~ 256). OV_M = rows per
# hashed n-gram table, OV_OD_W = lambda_2 of over-decoding (0 turns it off). ovss also applies SS_SCHEDULE to both heads.
OV_M = int(float(os.environ.get("OV_M", "12.8e6")))
OV_OD_W = float(os.environ.get("OV_OD_W", "0.1"))
# OV_FREEZE_AT > 0: the n-gram tables stop getting gradients from that step on (over_vocab_qwen3.oe_freeze_step). Run ids
# get -oefreeze<step>. With DATA_EPOCHS=2.4 at 300m, 4768 freezes them as the second pass over the subset starts.
OV_FREEZE_AT = int(os.environ.get("OV_FREEZE_AT", "0"))
# VARIANT=focal: the baseline with its cross-entropy replaced by focal loss (experiments.references.focal_qwen3);
# VARIANT=ovfocal: OV with focal loss on both of its heads. FOCAL_GAMMA is gamma; run ids end in -focal<gamma>.
FOCAL_GAMMA = float(os.environ.get("FOCAL_GAMMA", "1"))
# VARIANT=ovgram: OV with a real 2-gram output vocabulary in place of the product-decomposed over-decoding: (x_{t+1}, x_{t+2})
# hashed into OD_M classes, each with its own output embedding, scored jointly by a per-device sampled softmax
# (over_vocab_qwen3.hashed_od_loss). Run ids end in -odhash<OD_M/1e6>m.
OD_M = int(float(os.environ.get("OD_M", "12.8e6")))
# VARIANT=ovgram3: OV with real 2-gram AND 3-gram output vocabularies (od_orders (2, 3)), each its own hashed head at
# weight OV_OD_W; run ids end in -odhash<OD_M/1e6>m-o23.
# VARIANT=ovgramss: ovgram with SS_SCHEDULE on the main head too (the 2-gram head keeps its own per-device sampled
# softmax), the counterpart of ovss; run ids end in -odhash<OD_M/1e6>m-ss<...>.
OV_VARIANTS = ("ov", "ovss", "ovfocal", "ovgram", "ovgram3", "ovgramss")
# DATA_EPOCHS > 0 trains on a random subset of fineweb-edu-10B sized so the run makes that many passes over it: levanter
# shuffles (linear permutation, data seed 42), keeps the first steps / DATA_EPOCHS batches (max_train_batches) and
# restarts at its end. 1.2B makes 2.4 passes over the full 10.0B tokens; DATA_EPOCHS=2.4 reproduces that repetition at
# a smaller size, every other setting unchanged. Run tag -rep{epochs}.
DATA_EPOCHS = float(os.environ.get("DATA_EPOCHS", "0"))
# SYNTH_MIX (synth-pretrain, owner 2026-11-14: the training recipe is fixed, only the data changes): the training stream
# as a mixture of tokenized caches; model, optimizer, steps, batch, data seed and evaluation stay the baseline's.
# Entries "name:weight[:passes]" separated by commas. name fwe is the fineweb-edu-10B prebuilt cache (the baseline's
# component, kept first so it gets the baseline's shuffle key); any other name is the cache MARIN_PREFIX/synth/<name>/train
# (Marin tokenizer, BOS + text + EOS per document, as fineweb-edu). passes > 1 keeps the first weight x steps / passes
# batches of that component's shuffled sequences (max_train_batches; the mixture restarts it at its end), so the run reads
# it that many times. Weights are relative. SYNTH_LABEL names the mixture in the run id (tag -sd<label>).
SYNTH_MIX = os.environ.get("SYNTH_MIX", "")
SYNTH_LABEL = os.environ.get("SYNTH_LABEL", "")
# SYNTH_STAGES (synth-pretrain, owner popup 2026-11-18 ~12:4x ET, the data-order test): in place of SYNTH_MIX, a mixture
# whose weights change at given training steps. Stages separated by ";", each "STEP:name:weight,name:weight,..." with the
# first at step 0; names as in SYNTH_MIX; a component missing from a stage has weight 0 there. LmDataConfig takes the
# stages by training step and turns them into sequence indices itself (train_set: rescale_mixture_schedule_for_batch_schedule;
# w3005 passed sequence indices, which it multiplied by the batch again, so the second stage never started); STEP x batch
# must be a multiple of the mixture block (2048 sequences: 16 steps at batch 128). No passes: a component read past its
# end restarts (the mixture's restart strategy).
SYNTH_STAGES = os.environ.get("SYNTH_STAGES", "")
# SYNTH_CAPS (synth-pretrain, owner popup 2026-11-24, the multi-epoch 520m runs that may read only the 130m runs' data):
# "name:batches,..." keeps the first that many batches of a component's shuffled sequences (max_train_batches; the
# mixture restarts it at its end), in SYNTH_MIX (in place of the cap its passes give) and in SYNTH_STAGES (which has no
# passes otherwise). fwe:2479 at batch 256 keeps 634,624 sequences, inside the 634,752 that the 130m baseline reads.
SYNTH_CAPS = {e.split(":")[0]: int(e.split(":")[1]) for e in os.environ.get("SYNTH_CAPS", "").split(",") if e.strip()}


def _cap_name(name: str) -> str:
    return "fineweb-edu-10B" if name == "fwe" else f"synth/{name}"


def _synth_mix_entries() -> list[tuple[str, str, float, float]]:
    """(component name, cache path or None for fwe, weight, passes) for each SYNTH_MIX entry."""
    out = []
    for entry in SYNTH_MIX.split(","):
        parts = entry.strip().split(":")
        if len(parts) not in (2, 3) or not parts[0]:
            raise ValueError(f"SYNTH_MIX entry {entry!r}: name:weight[:passes]")
        name, w, p = parts[0], float(parts[1]), float(parts[2]) if len(parts) == 3 else 1.0
        if w < 0 or p < 1:
            raise ValueError(f"SYNTH_MIX entry {entry!r}: weight >= 0, passes >= 1")
        out.append(("fineweb-edu-10B", None, w, p) if name == "fwe" else (f"synth/{name}", f"{_PREFIX}/synth/{name}/train", w, p))
    names = [e[0] for e in out]
    if len(set(names)) != len(names) or sum(e[2] for e in out) <= 0:
        raise ValueError(f"SYNTH_MIX={SYNTH_MIX!r}: distinct names and a positive total weight")
    return out


def _synth_stage_entries() -> list[tuple[int, dict[str, tuple[str | None, float]]]]:
    """[(step, {component name: (cache path or None for fwe, weight)})] for each SYNTH_STAGES stage."""
    stages = []
    for part in SYNTH_STAGES.split(";"):
        step, _, spec = part.strip().partition(":")
        if not step.strip().isdigit() or not spec:
            raise ValueError(f"SYNTH_STAGES stage {part!r}: STEP:name:weight,...")
        ws = {}
        for entry in spec.split(","):
            bits = entry.strip().split(":")
            if len(bits) != 2 or not bits[0] or float(bits[1]) < 0:
                raise ValueError(f"SYNTH_STAGES entry {entry!r}: name:weight with weight >= 0")
            name = bits[0]
            ws["fineweb-edu-10B" if name == "fwe" else f"synth/{name}"] = (None if name == "fwe" else f"{_PREFIX}/synth/{name}/train", float(bits[1]))
        stages.append((int(step), ws))
    if stages[0][0] != 0 or any(b[0] <= a[0] for a, b in zip(stages, stages[1:])):
        raise ValueError(f"SYNTH_STAGES={SYNTH_STAGES!r}: the first stage starts at step 0 and the steps increase")
    if any(sum(w for _, w in ws.values()) <= 0 for _, ws in stages):
        raise ValueError(f"SYNTH_STAGES={SYNTH_STAGES!r}: every stage needs a positive total weight")
    return stages


def _synth_stage_data(data, batch: int):
    """The baseline's data config with the staged training weights of SYNTH_STAGES; the Paloma components are kept."""
    stages = _synth_stage_entries()
    components = {"fineweb-edu-10B": data.components["fineweb-edu-10B"]}   # first: the baseline's shuffle key
    for _, ws in stages:
        for name, (path, _) in ws.items():
            if name not in components:
                components[name] = _cache_component(path)
    for name, comp in data.components.items():   # the Paloma validation components, weight 0
        components.setdefault(name, comp)
    weight_stages = []
    for step, ws in stages:
        seq = step * batch
        if seq % data.mixture_block_size:
            raise ValueError(f"SYNTH_STAGES step {step}: {seq} sequences is not a multiple of the mixture block {data.mixture_block_size}")
        weight_stages.append((step, {name: ws.get(name, (None, 0.0))[1] for name in components}))   # by step: see above
    caps = {_cap_name(n): b for n, b in SYNTH_CAPS.items()}
    if any(n not in components for n in caps):
        raise ValueError(f"SYNTH_CAPS {SYNTH_CAPS}: every name must be a SYNTH_STAGES component")
    return dataclasses.replace(data, components=components, train_weights=weight_stages, max_train_batches=caps or None)


def _synth_mix_data(data, steps: int):
    """The baseline's data config with the training components and weights of SYNTH_MIX; the Paloma components are kept."""
    entries = _synth_mix_entries()
    total = sum(e[2] for e in entries)
    components = {"fineweb-edu-10B": data.components["fineweb-edu-10B"]}   # first: the baseline's shuffle key
    weights = {"fineweb-edu-10B": 0.0}
    caps = {}
    for name, path, w, p in entries:
        if path is not None:
            components[name] = _cache_component(path)
        weights[name] = w
        if p > 1:
            caps[name] = max(1, round(w / total * steps / p))
    for name, comp in data.components.items():   # the Paloma validation components, weight 0
        if name not in components:
            components[name] = comp
            weights[name] = 0.0
    for n, b in SYNTH_CAPS.items():
        if _cap_name(n) not in components:
            raise ValueError(f"SYNTH_CAPS {SYNTH_CAPS}: every name must be a SYNTH_MIX component")
        caps[_cap_name(n)] = b
    return dataclasses.replace(data, components=components, train_weights=weights, max_train_batches=caps or None)


def _eval_set_component(spec: str, *, is_fingerprint: bool = False):
    """Build a validation-only DatasetComponent from a synth cache name or absolute cache path."""
    from levanter.data.text.datasets import DatasetComponent, UrlDatasetSourceConfig
    from levanter.data.text.formats import TextLmDatasetFormat

    if os.path.isabs(spec):
        p = spec.rstrip("/")
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "shard_ledger.json")):
            base, split_dir = os.path.dirname(p), os.path.basename(p)
            key = os.path.basename(base)
            val_split = None if split_dir == "validation" else split_dir
        elif os.path.isdir(os.path.join(p, "validation")):
            base, key, val_split = p, os.path.basename(p), None
        elif os.path.isdir(os.path.join(p, "train")):
            base, key, val_split = p, os.path.basename(p), "train"
        elif is_fingerprint:
            base, key, val_split = p, os.path.basename(p), "train"
        else:
            raise FileNotFoundError(f"EVAL_SETS={spec!r}: no validation or train cache found")
    else:
        base = f"{_PREFIX}/synth/{spec}"
        key = spec
        if os.path.isdir(f"{base}/validation"):
            val_split = None
        elif os.path.isdir(f"{base}/train"):
            val_split = "train"
        elif is_fingerprint:
            val_split = "train"
        else:
            raise FileNotFoundError(f"EVAL_SETS={spec!r}: neither {base}/validation nor {base}/train exists")
    src = UrlDatasetSourceConfig(tags=[], train_urls=[], validation_urls=[], cache_dir=base, format=TextLmDatasetFormat())
    return key, DatasetComponent(source=src, cache_dir=base, format=src.format, tags=[], validation_cache_split=val_split)


def _replace_eval_sets(data, *, is_fingerprint: bool = False):
    """Replace all validation components with only the caches named in EVAL_SETS (weight 0 in training)."""
    components = {k: v for k, v in data.components.items() if not k.startswith("paloma/")}
    weights = data.train_weights
    if isinstance(weights, dict):
        weights = {k: v for k, v in weights.items() if k in components}
    elif isinstance(weights, list):
        weights = [(step, {k: v for k, v in ws.items() if k in components}) for step, ws in weights]
    for spec in EVAL_SETS:
        key, comp = _eval_set_component(spec, is_fingerprint=is_fingerprint)
        if key in components:
            raise ValueError(f"EVAL_SETS={spec!r}: component key {key!r} already exists in data.components")
        components[key] = comp
        if isinstance(weights, dict):
            weights[key] = 0.0
        elif isinstance(weights, list):
            for _, ws in weights:
                ws[key] = 0.0
    return dataclasses.replace(data, components=components, train_weights=weights)


# VOCAB_K > 0: the Marin tokenizer truncated to its K lowest-ranked tokens (experiments/references/small_vocab_tokenizer.py;
# specials at K..K+255), on fineweb-edu-10B and the Paloma sets converted to it (convert_small_vocab_cache.py). Fixed
# text: the step count grows by the token ratio of the converted training data, so a run reads the same text the same
# number of passes (with DATA_EPOCHS too). Compare runs by bits per byte. Run ids get -v<K/1000>k, or -bytes for
# K=256 (the 256 byte tokens, no merges).
VOCAB_K = int(os.environ.get("VOCAB_K", "0"))
# TPP: training tokens per parameter, as a multiple of the speedrun recipe's ~20 (owner, 2026-10-09: the overtrained
# regime). TPP=200 trains 10x the recipe's steps on the same data (levanter restarts a finished dataset, so all of
# fineweb-edu-10B is 2.6 passes at 130m), every other setting unchanged: the learning-rate schedule stretches with the
# steps. Evaluations every TPP/40 x as many steps (5000 at TPP=200). Run tag -tpp<TPP>.
TPP = float(os.environ.get("TPP", "20"))
if TPP < 20:
    raise ValueError(f"TPP={TPP}: 20 (the recipe) or more")
if VOCAB_K and VOCAB_K < 1000 and VOCAB_K not in (256, 512):
    raise ValueError(f"VOCAB_K={VOCAB_K}: 256 (bytes, run tag -bytes), 512 (tag -v512; owner 2026-10-31 '补一下512') or a multiple of 1000 (tag -v<K/1000>k)")
# VOCAB_SET=f<T> (owner popup 2026-10-27, "B 按频率选词表"): the 8K truncation of the Marin tokenizer plus every Marin token
# seen at least T times in the repeated eighth (small_vocab_tokenizer.py build-freq); every other token is written with
# its pieces under that vocabulary. Data, step count and evaluations as VOCAB_K; run tag -f<T>; plain runs only.
# VOCAB_SET=bpe<K/1000>k (owner 2026-10-31, "检查有没有实验遗漏我们补一下"; the control for the truncations): a byte-level BPE
# trained afresh to K ordinary tokens on a uniform sample of fineweb-edu (fresh_bpe_tokenizer.py), caches converted through
# the text (convert_small_vocab_cache.py); everything else as v<K>. Run tag -bpe<K/1000>k; plain runs only.
VOCAB_SET = os.environ.get("VOCAB_SET", "")
VOCAB_NAME = VOCAB_SET or (f"v{VOCAB_K}" if VOCAB_K else "")
# VARIANT=cv: the Marin tokenizer with its input embedding (CV_SIDE=in), output head (out) or both composed from the rows of
# its CV_K-token truncation (composed_vocab_qwen3.py; vocabulary Q4 and Q5). Run tag -cv<side><CV_K/1000>k.
# CV_OUT_REDUCE=sum: an output row is the sum of its pieces' rows, not their mean (the mean caps a token's logit at its
# largest piece's); run tag -sum.
CV_SIDE = os.environ.get("CV_SIDE", "in")
CV_OUT_REDUCE = os.environ.get("CV_OUT_REDUCE", "mean")
if CV_OUT_REDUCE not in ("mean", "sum"):
    raise ValueError(f"CV_OUT_REDUCE={CV_OUT_REDUCE!r}: mean or sum")
if CV_OUT_REDUCE != "mean" and (os.environ.get("VARIANT") != "cv" or CV_SIDE == "in"):
    raise ValueError("CV_OUT_REDUCE=sum needs VARIANT=cv with a composed output head (CV_SIDE=out or both)")
CV_K = int(os.environ.get("CV_K", "8000"))
# VARIANT=fo (owner, 2026-10-11; vocabulary Q5 causal test): the Marin tokenizer whose output rows of the tokens outside
# the FO_K-token truncation stay at their initial values (table_variants_qwen3.py). Run tag -fo<FO_K/1000>k.
# VARIANT=lr (owner, 2026-10-11; Q9, parameter-count control): input and output tables each the product of a [V, LR_RANK]
# and an [LR_RANK, D] matrix (r = 48 gives the 300m model the 8K truncation's ~115M parameters). Run tag -lr<LR_RANK>.
FO_K = int(os.environ.get("FO_K", "8000"))
LR_RANK = int(os.environ.get("LR_RANK", "48"))
# Q10 (owner, 2026-10-11): can the Marin tokenizer repeat data as well as the 8K truncation?
# VARIANT=rm: from pass RM_FROM_PASS of DATA_EPOCHS on, no loss on targets outside the RM_K truncation (tag -rm<K/1000>kp<pass>).
# RM_MODE (owner, 2026-10-13, after the plain mask collapsed the rare tokens): loss (default, the mask alone) | freeze (also
# MuonH frozen on the rare output rows from the same update, freeze_rows_muonh.py, with AdamH's norm-preserving step taken
# on the kept rows alone so they keep about their baseline rate; tag suffix f) | drop (freeze, and the rare ids also leave
# the training softmax from that step, rm_drop; tag suffix d).
# VARIANT=cvr: the composed input table (VARIANT=cv, CV_SIDE=in) plus a residual row per rare token at CV_RES_SCALE (tag
# -cvin<K/1000>k-res<scale>). PASS_DATA=rs | bpd<p>: the repeated part's 8 passes read from a pre-built cache
# (vocab_materialize_passes.py, MARIN_PREFIX/materialized/<size>[-v<K>k]-rep8-<PASS_DATA>/train): pass 1 the baseline's
# subset in its order, passes 2-8 each in a new order (rs), and with a new BPE-dropout p segmentation (bpd<p>; more tokens,
# so the steps cover all 8 passes of text). The cache is read in order (no shuffle); tag -<PASS_DATA> after -rep8.
# VARIANT=fop (owner, 2026-10-12; Q5b after the fo gate failed): the baseline model, with MuonH frozen on the output rows
# of the tokens outside the FO_K truncation (specials excluded) from pass FOP_FROM_PASS of 8 on, i.e. from update
# round(steps / 8) * (FOP_FROM_PASS - 1), in the full-data run too (freeze_rows_muonh.py). Run tag -fop<FO_K/1000>kp<pass>.
FOP_FROM_PASS = int(os.environ.get("FOP_FROM_PASS", "2"))
# FOP_BLOCK_NORM=1 (2026-10-13 review): AdamH's norm-preserving head step on the kept rows alone after the freeze, so they
# keep about their baseline rate instead of ~4x (freeze_rows_muonh.py, freeze_block_norm); run tag suffix b.
FOP_BLOCK_NORM = os.environ.get("FOP_BLOCK_NORM", "0") == "1"
# FOP_SLOW > 0 (owner, 2026-10-14; Q5b follow-up G): with VARIANT=fop and FOP_BLOCK_NORM=1, the rare output rows are
# slowed instead of stopped: they keep learning at FOP_SLOW times the learning rate on their own block
# (freeze_rows_muonh.py, freeze_rare_scale); run tag suffix -slow<FOP_SLOW>.
FOP_SLOW = float(os.environ.get("FOP_SLOW", "0"))
# FOP_IN=1 (owner, 2026-10-14; follow-up I): with VARIANT=fop, FOP_BLOCK_NORM=1 and FOP_SLOW > 0, the rare INPUT rows also
# stop from the same update, as VARIANT=fip does (freeze_rows_muonh.py, freeze_also_embed); run tag suffix -in.
FOP_IN = os.environ.get("FOP_IN", "0") == "1"
# CVR_RES_FREEZE=1 (owner, 2026-10-14; follow-up J): with VARIANT=cvr, every residual row stops from update
# round(steps / 8) * (FOP_FROM_PASS - 1), in the full-data run too (freeze_rows_muonh.py, freeze_table="res"); the shared
# piece rows keep learning. Run tag suffix -resfp<pass>.
CVR_RES_FREEZE = os.environ.get("CVR_RES_FREEZE", "0") == "1"
# CVR_OUT_SLOW > 0 (owner, 2026-10-14; follow-up L): with VARIANT=cvr (CV_SIDE=in), the rare OUTPUT rows (ids FO_K ..
# V-257) learn at CVR_OUT_SLOW times the learning rate from update round(steps / 8) * (FOP_FROM_PASS - 1) on, in the
# full-data run too, as VARIANT=fop with FOP_BLOCK_NORM=1 and FOP_SLOW (freeze_rows_muonh.py, freeze_rare_scale). Run tag
# suffix -oslow<CVR_OUT_SLOW>. VARIANT=cvr with CV_SIDE=both (follow-up K) composes the output head too, with its own
# residual rows at CV_RES_SCALE (table_variants_qwen3.ComposedBothResidualQwen3Config); tag -cvboth<K/1000>k-res<scale>.
CVR_OUT_SLOW = float(os.environ.get("CVR_OUT_SLOW", "0"))
# VARIANT=fip (owner, 2026-10-13; Q4c): as fop, with the rare tokens' INPUT rows (the embedding, MuonH's plain-Adam group)
# frozen instead of their output rows, from update round(steps / 8) * (FOP_FROM_PASS - 1), in the full-data run too; the
# same FO_K and FOP_FROM_PASS knobs. Run tag -fip<FO_K/1000>kp<pass>.
RM_K = int(os.environ.get("RM_K", "8000"))
RM_FROM_PASS = int(os.environ.get("RM_FROM_PASS", "5"))
RM_MODE = os.environ.get("RM_MODE", "loss")
if RM_MODE not in ("loss", "freeze", "drop"):
    raise ValueError(f"RM_MODE={RM_MODE!r}: loss, freeze or drop")
CV_RES_SCALE = float(os.environ.get("CV_RES_SCALE", "0.1"))
# VARIANT=cvd (owner, 2026-10-13; Q10 rescue C): the baseline's own input table; in training, a rare input token's row is
# replaced with probability CVD_P by the mean of its CV_K-token pieces' rows (ComposedDropoutQwen3Config); evaluation uses
# the own rows. Tag -cvd<K/1000>k-p<CVD_P>.
CVD_P = float(os.environ.get("CVD_P", "0.5"))
# CVD_FROM_PASS=p (Q10h, owner popup 2026-10-16): cvd replaces only from the first update of repeated pass p of 8, i.e.
# from update round(steps / 8) * (p - 1); 8-pass runs only, whose full-data point is the baseline itself (a run without
# repetition never replaces). Tag -fp<p> after -p<CVD_P>.
CVD_FROM_PASS = int(os.environ.get("CVD_FROM_PASS", "0"))
# CVD_MODE (Q10i ablations, owner popup 2026-10-17): pieces (cvd), grad (own row, gradient blocked at the drawn positions),
# unk (one shared learned row for every replaced rare token) or detach (pieces' mean without a gradient into the pieces).
# Tag -m<mode> after -p<CVD_P> for every mode but pieces.
CVD_MODE = os.environ.get("CVD_MODE", "pieces")
# VARIANT=drop (goal of 2026-10-21, owner popup "dropout 从第 2 遍起"): residual dropout DROP_P on the attention and MLP
# outputs of every layer (ResidualDropoutQwen3Config), in training only; DROP_FROM_PASS=p turns it on from the first update
# of repeated pass p of 8, so the full-data point is the tokenizer's own. Works with any VOCAB_K. Tag -drop<p>[-fp<pass>].
DROP_P = float(os.environ.get("DROP_P", "0.1"))
DROP_FROM_PASS = int(os.environ.get("DROP_FROM_PASS", "0"))
# VARIANT=unismooth (owner popup 2026-10-25, "单字分布平滑"): from the first update of pass US_FROM_PASS of 8 on, each training
# target becomes (1 - US_EPS) onehot + US_EPS * u, u = the token counts of the repeated subset (unismooth_qwen3.py; counts
# in logs/vocab_token_losses/subset_counts_<K>.npy, K = 128000 or 8000). Evaluation is plain CE. Tag -us<eps>-fp<pass>.
US_EPS = float(os.environ.get("US_EPS", "0.05"))
US_FROM_PASS = int(os.environ.get("US_FROM_PASS", "0"))
# VARIANT=selfkd (owner 2026-10-30, self-distillation in the repeated passes): from the first update of pass KD_FROM_PASS of 8
# on, each training position's loss is (1 - KD_ALPHA) CE + KD_ALPHA KL(teacher || student), the teacher frozen at the run's
# own weights that update reads (selfkd_qwen3.py: the teacher lives in the model, so a --partial resume restores it; the
# optimizer skips it and copies the student into it once). 8-pass runs only: the full-data run never distils (its point is
# the plain one). Evaluation is plain CE. Tag -kd<alpha>-fp<pass>.
KD_ALPHA = float(os.environ.get("KD_ALPHA", "0.5"))
KD_FROM_PASS = int(os.environ.get("KD_FROM_PASS", "2"))
# VARIANT=flood (owner popup 2026-10-25, the four extra jobs): from the first update of pass FL_FROM_PASS of 8 on, the batch
# loss L becomes |L - b| + b (Ishida et al. 2020), b = the step's level from logs/vocab_flood/level_<K>_f<FL_F>.npy
# (scripts/della/flood_levels.py): the unique-token run's smoothed train loss, moved a share FL_F toward the plain 8-pass
# run's. FL_F = 0 keeps the 8-pass run from fitting its repeated text better than the unique run (flood_qwen3.py).
# Evaluation is plain. Tag -fl<f>-fp<pass>.
FL_F = float(os.environ.get("FL_F", "0"))
FL_FROM_PASS = int(os.environ.get("FL_FROM_PASS", "0"))
# VARIANT=inoise (goal of 2026-10-21, owner popup, parallel batch C and D): input noise in training (InputNoiseQwen3Config):
# each input position with probability INOISE_P gets a zero row (INOISE_MODE=zero, embedding dropout) or a uniformly random
# ordinary token (rand), from the first update of repeated pass INOISE_FROM_PASS. Any VOCAB_K. Tag -in<mode><p>[-fp<pass>].
INOISE_P = float(os.environ.get("INOISE_P", "0.1"))
INOISE_MODE = os.environ.get("INOISE_MODE", "zero")
INOISE_FROM_PASS = int(os.environ.get("INOISE_FROM_PASS", "0"))
# INOISE_RAND_MAX=n (owner popup 2026-10-23): rand draws only ids below n (8000: the 8K truncation's tokens). Tag -r<n/1000>k.
INOISE_RAND_MAX = int(os.environ.get("INOISE_RAND_MAX", "0"))
PASS_DATA = os.environ.get("PASS_DATA", "")
if PASS_DATA and not (PASS_DATA in ("rs", "repack") or (PASS_DATA.startswith("bpd") and 0 < float(PASS_DATA[3:]) < 1) or (PASS_DATA.startswith("rsplit") and 0 < float(PASS_DATA[6:]) <= 1) or PASS_DATA.startswith("vs")):
    raise ValueError(f"PASS_DATA={PASS_DATA!r}: rs or bpd<p> with 0 < p < 1")
# PASS_DATA=vs<arm> (owner 2026-11-04, a friend's two ideas): a vocabulary that shrinks as data repeats. The cache holds the Marin
# tokenizer's repeated eighth with each pass or window tokenized at some K (vocab_shrink_passes.py); the run's model and optimizer
# take their K schedule from its meta.json (vocab_shrink_qwen3.py), and evaluation reads Paloma at the arm's K (paloma-v<K>m).
# VS_HEAD_RATE, VS_HEAD_SCALE (owner popup 2026-11-04, the cause of the every-row run's gain at 16K): a run at one K only. The first multiplies the
# kept head rows' AdamH step, the second the head at init. Tags -hr<rate>, -hs<scale> after -<PASS_DATA>.
VS_HEAD_RATE = float(os.environ.get("VS_HEAD_RATE", "1"))
VS_HEAD_SCALE = float(os.environ.get("VS_HEAD_SCALE", "1"))
if (VS_HEAD_RATE != 1 or VS_HEAD_SCALE != 1) and not PASS_DATA.startswith("vs"):
    raise ValueError("VS_HEAD_RATE, VS_HEAD_SCALE: only with PASS_DATA=vs*")
if CV_SIDE not in ("in", "out", "both"):
    raise ValueError(f"CV_SIDE={CV_SIDE!r}: in, out or both")
_PREFIX = os.environ.get("MARIN_PREFIX", "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big")


def _vocab_ratio(k: int) -> float:
    """Converted / original training tokens of fineweb-edu-10B for the K-token tokenizer (written by the conversion)."""
    import json
    path = f"{_PREFIX}/tokenized/convert_{VOCAB_SET or 'v' + str(k)}.json"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run scripts/della/convert_small_vocab.sbatch for K={k} first")
    return json.load(open(path))["fineweb-edu-10B"]["ratio"]


def _rm_from_step(s: dict) -> int:
    """VARIANT=rm: the first masked train step, round(steps * (RM_FROM_PASS - 1) / 8) (5722 at 300m, 2 steps into pass 5,
    as the plain mask's run; passes are round(steps / 8) = 1430 steps). A smoke test masks from the
    same share of its own steps, so it runs both sides of the switch; the plain mask (RM_MODE=loss) keeps its formula."""
    if RM_MODE == "loss":
        return round(s["steps"] * (RM_FROM_PASS - 1) / DATA_EPOCHS)
    return round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) * (RM_FROM_PASS - 1) / DATA_EPOCHS)


def _pass_data_dir(size: str) -> str:
    return f"{_PREFIX}/materialized/{size}" + (f"-v{VOCAB_K // 1000}k" if VOCAB_K and VOCAB_K != 256 else "-bytes" if VOCAB_K == 256 else "") + f"-rep8-{PASS_DATA}"


def _pass_data_meta(size: str) -> dict:
    p = _pass_data_dir(size) + "/meta.json"
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} is missing: build the passes first (vocab_materialize_passes.py)")
    return json.load(open(p))


def _vs_schedule(size: str, batch: int) -> dict:
    """PASS_DATA=vs*: vs_ks, vs_steps and vs_eval_k from the cache's meta.json. A pass of one view runs at its K from its first
    step on; with several views in a pass every row stays in the softmax. A smoke scales the cuts into its own steps."""
    m = _pass_data_meta(size)
    if m.get("wide") or any(len(p) > 1 for p in m["schedule"]):
        return dict(vs_ks="128000", vs_steps="0", vs_eval_k=m["eval_k"])
    ks, steps, done = [], [], 0
    for views, n in zip(m["schedule"], m["pass_sequences"]):
        k = int(next(iter(views)))
        if not ks or ks[-1] != k:
            ks.append(k)
            steps.append(done // batch)
        done += n
    if SMOKE_STEPS:
        steps = [round(x * SMOKE_STEPS / (m["sequences"] // batch)) for x in steps]
    return dict(vs_ks=",".join(map(str, ks)), vs_steps=",".join(map(str, steps)), vs_eval_k=m["eval_k"])


def _cache_component(path):
    from levanter.data.text.datasets import DatasetComponent, UrlDatasetSourceConfig
    from levanter.data.text.formats import TextLmDatasetFormat
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{path} is missing")
    src = UrlDatasetSourceConfig(tags=[], train_urls=[], validation_urls=[], cache_dir=os.path.dirname(path), format=TextLmDatasetFormat())
    return DatasetComponent(source=src, cache_dir=src.cache_dir, format=src.format, tags=[])


def _small_vocab_data(k: int, train_names, validation_names):
    """The run's data config with every component pointed at its K-token conversion, under the same component names (so
    the eval metric keys match the full-vocabulary runs)."""
    from levanter.data.text.datasets import DatasetComponent, LmDataConfig, UrlDatasetSourceConfig
    from levanter.data.text.formats import TextLmDatasetFormat

    def comp(path):
        if not os.path.isdir(path):
            raise FileNotFoundError(f"{path} is missing: run the K={k} conversion first")
        src = UrlDatasetSourceConfig(tags=[], train_urls=[], validation_urls=[], cache_dir=os.path.dirname(path), format=TextLmDatasetFormat())
        return DatasetComponent(source=src, cache_dir=src.cache_dir, format=src.format, tags=[])

    components, weights = {}, {}
    for name in train_names:
        assert name == "fineweb-edu-10B", name
        components[name], weights[name] = comp(f"{_PREFIX}/fineweb-edu-10B-{BYTE_CACHE or VOCAB_SET or 'v' + str(k)}/train"), 1.0
    for name in validation_names:   # paloma/<subset>-marin-tokenizer
        sub = name.split("/", 1)[1].rsplit("-marin-tokenizer", 1)[0]
        components[name], weights[name] = comp(f"{_PREFIX}/tokenized/paloma-{BYTE_CACHE or VOCAB_SET or 'v' + str(k)}/{sub}/validation"), 0.0
    return LmDataConfig(components=components, train_weights=weights, tokenizer=f"{_PREFIX}/tokenizers/marin-small/{VOCAB_SET or 'v' + str(k)}",
                        cache_dir=None, shuffle=True, permutation_type="linear")
if VARIANT in ("cv", "fo", "fop", "fip", "lr", "rm", "cvr") and VOCAB_K:
    raise ValueError(f"VARIANT={VARIANT} keeps the Marin tokenizer: unset VOCAB_K")
# VARIANT=cvd on a truncation (survey idea 1, owner popup 2026-10-21): the 64K, 32K and 16K tokenizers are prefixes of the
# Marin tokenizer, so their rare tokens (ids CV_K and up) are replaced by the 8K pieces through the cut map expand_v<K>k.npz
# (vocab_cut_expand_map.py)
if VARIANT in ("cvd", "cvdflood") and VOCAB_K not in (0, 16000, 32000, 64000):
    raise ValueError(f"VARIANT=cvd with VOCAB_K={VOCAB_K}: the Marin tokenizer or its 64K, 32K or 16K truncation")
# LAZY_EMBED_FROM_PASS=p (survey idea 6, owner popup 2026-10-21): from the first update of repeated pass p of 8, input
# embedding rows of tokens absent from the batch get no update (LazyEmbedMuonHConfig; Adam moments decay as before). Tag -lazyfp<p>.
LAZY_EMBED_FROM_PASS = int(os.environ.get("LAZY_EMBED_FROM_PASS", "0"))
# EMBED_WD_PERIOD=T with EMBED_WD_FROM_PASS=p (survey idea 9, owner popup 2026-10-21): from the first update of repeated pass
# p, decoupled weight decay on the input embedding (EmbedWDMuonHConfig) with wd = 1 / (adam_lr * steps per pass * T), so
# a row keeps about T passes of updates at the peak learning rate (kexue.fm/archives/11459). Tag -ewd<T>-fp<p>.
EMBED_WD_PERIOD = float(os.environ.get("EMBED_WD_PERIOD", "0"))
EMBED_WD_FROM_PASS = int(os.environ.get("EMBED_WD_FROM_PASS", "0"))
# LR_MULT=m with LR_MULT_FROM_PASS=p (survey idea 10, owner popup 2026-10-21): from the first update of repeated pass p,
# the main learning rate (MuonH linears and AdamH head; not adam_lr) times m, cosine shape kept (LrMultMuonHConfig). Tag -lrx<m>-fp<p>.
# On a unique-token run (DATA_EPOCHS unset; owner popup 2026-10-22, the control for the 8K x2 result) the change starts at
# the same step, total steps / 8 * (p - 1), where pass p would start in the 8-pass run.
LR_MULT = float(os.environ.get("LR_MULT", "0"))
LR_MULT_FROM_PASS = int(os.environ.get("LR_MULT_FROM_PASS", "0"))
# LR_MULT=m without LR_MULT_FROM_PASS (GAU-2 tuning, owner 2026-11-27): the peak Muon lr and the peak Adam lr times m
# for the whole run (130m: lr 0.02 x m, adam_lr 0.008 x m); the schedule shape is unchanged. Tag -lrx<m>, no -fp.
PEAK_LR_MULT = LR_MULT if LR_MULT and not LR_MULT_FROM_PASS else 0.0
# HYBRID_NORM=0 (GAU-2, owner 2026-11-27; kexue.fm/archives/8990): hybrid_norm=False, so each sublayer keeps its input
# pre-norm and the model its final norm, but the post-sublayer RMSNorm goes (GAU: post_gau_layernorm), which would scale
# the small initial GAU output back to unit variance. Unset or 1 keeps hybrid_norm=True. Tag -nopost.
if os.environ.get("HYBRID_NORM", "") not in ("", "0", "1"):
    raise ValueError(f"HYBRID_NORM={os.environ['HYBRID_NORM']!r}: unset, 0 or 1")
HYBRID_NORM = os.environ.get("HYBRID_NORM", "") != "0"
# LR_SCHED=wsd (owner popup 2026-10-28, "A WSD+EMA"): after warmup the learning rate stays at its peak, then falls linearly to
# MIN_LR_RATIO x peak over the last LR_DECAY of the steps (Levanter linear schedule with decay=LR_DECAY), instead of the
# size's cosine. MIN_LR_RATIO=r (owner popup 2026-10-28, "B 余弦底 30%"): the schedule ends at r x peak, not 0. Both act on
# the main and the Adam rate alike, in unique-token and repeated runs alike. Tags -wsd<LR_DECAY>, -minlr<r>.
LR_SCHED = os.environ.get("LR_SCHED", "")
LR_DECAY = float(os.environ.get("LR_DECAY", "0.2"))
MIN_LR_RATIO = float(os.environ.get("MIN_LR_RATIO", "0"))
# LR_CYCLES=n (owner 2026-10-30, new directions): the size's cosine split into n cycles (Levanter cycles), each rewarmed over
# 5% of its steps and decayed to MIN_LR_RATIO; with n = 8 and 8 passes every pass ends in a low-rate stretch. Tag -cyc<n>.
LR_CYCLES = int(os.environ.get("LR_CYCLES", "0"))
if LR_SCHED not in ("", "wsd") or not 0 < LR_DECAY < 1 or not 0 <= MIN_LR_RATIO < 1:
    raise ValueError(f"LR_SCHED={LR_SCHED!r} LR_DECAY={LR_DECAY} MIN_LR_RATIO={MIN_LR_RATIO}: LR_SCHED is empty or wsd, 0 < LR_DECAY < 1, 0 <= MIN_LR_RATIO < 1")
# OPT=muon (owner 2026-10-28: "换一个标准muon用很高的weight decay，大于1"; popup "128K+8K x wd 0.1/1.6/3.2"): standard Muon
# (Levanter MuonConfig, decoupled decay p -= lr * wd * p on the Muon matrices and the AdamW group) instead of MuonH, with the
# 300m 1x-Chinchilla optimum of Wen et al. 2025 (arXiv 2509.02046, Table 86): lr 0.008, adam lr 0.0024, beta1 0.8, beta2
# 0.98, eps 1e-15, momentum 0.98, muon eps 1e-5, linear schedule decaying over the last 80% of the steps, no warmup, max grad
# norm 1, and weight decay MUON_WD (their optimum 0.1; Kim et al. 2025, arXiv 2509.14786, find 1.6 at 300M on repeated
# data). Levanter's default mask decays every Linear (the Muon matrices and lm_head), not the embedding or the norms.
# 300m; VARIANT baseline, or inoise / drop (model-side noise, 2026-10-29). LR_SCHED=wsd (2026-10-31, owner "检查有没有实验遗漏我们补一下": the best decay per arm stacked with a shorter decay) moves the start of the linear decay from 20% to 1 - LR_DECAY of the steps; EMA_BETA works as for MuonH. The norm guard (LEVANTER_NORM_GUARD) assumes MuonH's constant norms, so it must be 0.
# Tag -muonwd<MUON_WD>.
# VARIANT=hnet (owner 2026-10-28, after Cartesia's "From Tokens to Bytes I/II"; popup "再加一个 H-Net 实验"): a one-stage H-Net on
# the bytes (experiments/references/hnet_qwen3.py): HNET_ENC encoder and HNET_DEC decoder layers at every byte, the size's layers
# as the main network on learned chunks of HNET_N target bytes. Needs VOCAB_K=256 and the segmented attention (fa4 or
# jax_flash: the main network's chunk mask has no THD metadata). Tag -hnet<enc>x<dec>n<N>. HNET_ROUTE=causal (2026-11-01, popup
# "排队"; Cartesia's no-lookahead remark): byte t's boundary reads only the encoder states before t (HNetRoute); tag -rcausal.
# HNET_ROUTE=fixed (2026-11-03, popup "全部 7 组"): a chunk every round(HNET_N) bytes from each document's start; tag -rfixed.
HNET_ENC = int(os.environ.get("HNET_ENC", "2"))
HNET_DEC = int(os.environ.get("HNET_DEC", "2"))
HNET_N = float(os.environ.get("HNET_N", "4.74"))
HNET_ROUTE = HNetRoute(os.environ.get("HNET_ROUTE", "start"))
if HNET_ROUTE != HNetRoute.START and VARIANT != "hnet":
    raise ValueError("HNET_ROUTE needs VARIANT=hnet")
# H-Net ablations (owner popup 2026-11-03; hnet_qwen3.py docstring), tags after -hnet<enc>x<dec>n<N>[-r<route>]:
# HNET_ROUTE=space: a chunk after every whitespace byte (tag -rspace). HNET_ROUTE=word: as space, but a run of whitespace joins the
# chunk before it (tag -rword; owner popup 2026-11-05 "跑"). HNET_ROUTE=bpe: the 128K Marin tokenizer's tokens as
# chunks, from the token-start caches fineweb-edu-10B-v256ts / paloma-v256ts (convert_token_start_cache.py; tag -rbpe).
# HNET_FREEZE_FROM_PASS=p: the chunker (byte embedding, encoder, q_proj, k_proj) stops from update round(steps / 8) * (p - 1),
# in the unique-text run too (hnet_freeze_muonh.py; tag -chfz<p>). HNET_NO_ROUTE_GRAD=1: only the ratio loss trains q and k
# (tag -nrg). HNET_NO_RESIDUAL=1: no R h_t (tag -nores). HNET_NO_EMA=1: z_j = c_j (tag -noema). HNET_EMA_STOP=1: the EMA blends and
# passes no gradient to the routing (tag -emastop; owner popup 2026-11-05). HNET_SLOT_MARGIN: main-network
# slots per window = window / N x margin, rounded up to 128 (tag -sm<m> when it is not 1.25).
HNET_FREEZE_FROM_PASS = int(os.environ.get("HNET_FREEZE_FROM_PASS", "0"))
HNET_NO_ROUTE_GRAD = os.environ.get("HNET_NO_ROUTE_GRAD", "0") == "1"
HNET_NO_RESIDUAL = os.environ.get("HNET_NO_RESIDUAL", "0") == "1"
HNET_NO_EMA = os.environ.get("HNET_NO_EMA", "0") == "1"
HNET_EMA_STOP = os.environ.get("HNET_EMA_STOP", "0") == "1"
HNET_SLOT_MARGIN = float(os.environ.get("HNET_SLOT_MARGIN", "1.25"))
if (HNET_FREEZE_FROM_PASS or HNET_NO_ROUTE_GRAD or HNET_NO_RESIDUAL or HNET_NO_EMA or HNET_EMA_STOP or HNET_SLOT_MARGIN != 1.25) and VARIANT != "hnet":
    raise ValueError("HNET_FREEZE_FROM_PASS, HNET_NO_ROUTE_GRAD, HNET_NO_RESIDUAL, HNET_NO_EMA, HNET_EMA_STOP and HNET_SLOT_MARGIN need VARIANT=hnet")
if HNET_FREEZE_FROM_PASS and not 2 <= HNET_FREEZE_FROM_PASS <= 8:
    raise ValueError(f"HNET_FREEZE_FROM_PASS={HNET_FREEZE_FROM_PASS}: 2..8 (the chunker learns in pass 1)")
# route=bpe reads the token-start caches (byte ids, + 512 where a Marin token starts) under the bytes' component names
BYTE_CACHE = "v256ts" if VARIANT == "hnet" and HNET_ROUTE == HNetRoute.BPE else ""
OPT = os.environ.get("OPT", "muonh")
MUON_WD = float(os.environ.get("MUON_WD", "0.1"))
# MUON_LR_MULT (2026-10-30, stage 2 of the test of Baron et al. 2026, arXiv 2610.37842, whose eta is a multiplier on every
# group's rate): with OPT=muon, scales the Muon and the AdamW learning rates (0.008, 0.0024); the coupled decay p -= lr * wd * p
# scales with it. Tag -lrm<m> after -muonwd<wd>.
MUON_LR_MULT = float(os.environ.get("MUON_LR_MULT", "1"))
if MUON_LR_MULT != 1 and OPT != "muon":
    raise ValueError("MUON_LR_MULT needs OPT=muon")
if OPT not in ("muonh", "muon"):
    raise ValueError(f"OPT={OPT!r}: muonh or muon")
# CVD_RATE_COUNT=C (survey idea 4, owner popup 2026-10-21): with VARIANT=cvd on the Marin tokenizer at 300m, a rare token
# with c occurrences in the 1/8 subset is replaced with probability CVD_P * min(1, C / c) (subset_counts_300m_v128k.npy,
# pass 1 of the rs cache). Tag -rc<C> after -p<CVD_P>.
CVD_RATE_COUNT = int(os.environ.get("CVD_RATE_COUNT", "0"))
# DTP=lambda with DTP_FROM_PASS=p (survey idea 7, owner popup 2026-10-21): from the first update of repeated pass p, the
# rare input rows (ids CV_K .. V-257) decay toward the mean of their CV_K-token pieces' rows at rate adam_lr * lambda
# (DecayToPiecesMuonHConfig). Tag -dtp<lambda>-fp<p>.
DTP = float(os.environ.get("DTP", "0"))
if VOCAB_SET and (VOCAB_K or VARIANT != "baseline" or PASS_DATA or DTP or not VOCAB_SET.startswith(("f", "bpe"))):
    raise ValueError(f"VOCAB_SET={VOCAB_SET}: f<T> or bpe<K/1000>k, plain runs only (no VOCAB_K, VARIANT, PASS_DATA or DTP)")
DTP_FROM_PASS = int(os.environ.get("DTP_FROM_PASS", "0"))
if VARIANT not in ("baseline", "fbt", "ss", "ov", "ovss", "ovfocal", "ovgram", "ovgram3", "ovgramss", "focal", "cv", "fo", "fop", "fip", "lr", "rm", "cvr", "cvd", "drop", "inoise", "unismooth", "selfkd", "flood", "cvdflood", "hnet", *OBJECTIVE_VARIANTS):
    raise ValueError(f"unknown VARIANT={VARIANT!r}")
if FFN_AS_ATTN and VARIANT != "baseline":
    raise ValueError("FFN_AS_ATTN=1 requires VARIANT=baseline")
if FFN_AS_ATTN and PASS_DATA.startswith("vs"):
    raise ValueError("FFN_AS_ATTN=1 does not support PASS_DATA=vs*")
if ARCH in ("gau", "mhgau") and (VARIANT != "baseline" or FFN_AS_ATTN or PASS_DATA.startswith("vs")):
    raise ValueError(f"ARCH={ARCH} requires VARIANT=baseline, FFN_AS_ATTN=0, and no PASS_DATA=vs*")
if not HYBRID_NORM and (VARIANT != "baseline" or FFN_AS_ATTN):
    raise ValueError("HYBRID_NORM=0 requires VARIANT=baseline and FFN_AS_ATTN=0 (Qwen3 or ARCH=gau)")
if EVAL_SETS and VOCAB_NAME:
    raise ValueError("EVAL_SETS does not support VOCAB_K / VOCAB_SET")
INIT_FROM = os.environ.get("INIT_FROM") or None
TOTAL_STEPS = int(os.environ["TOTAL_STEPS"]) if os.environ.get("TOTAL_STEPS") else None
CPT_TAG = os.environ.get("CPT_TAG", "-cpt") if INIT_FROM else ""
# Transcribed from the original runs' W&B configs; ref_c4_en_bpb is their final eval/paloma/c4_en/bpb.
SIZES = {
    "130m": dict(hidden=512, inter=1792, layers=6, heads=8, kv=8, batch=128, steps=4959, lr=0.02, adam_lr=0.008, eps=1e-20, momentum=0.95, schedule="linear", decay=0.8, warmup=0, max_grad_norm=1.0, ref_c4_en_bpb=1.16354),
    # gau-ladder (owner 2026-11-29): the 130m recipe (6 layers, inter 3.5 d, head_dim 64, batch 128, MuonH, linear schedule)
    # at other widths; trunk 8.9M (d=320) and 51.3M (d=768). Steps: 20 tokens per total parameter (Chinchilla), at 524,288
    # tokens per step: round(20 x (trunk + 2 x 128,256 x d) / 524,288) = 3471 and 9473.
    "l6d320": dict(hidden=320, inter=1120, layers=6, heads=5, kv=5, batch=128, steps=3471, lr=0.02, adam_lr=0.008, eps=1e-20, momentum=0.95, schedule="linear", decay=0.8, warmup=0, max_grad_norm=1.0, ref_c4_en_bpb=None),
    "l6d768": dict(hidden=768, inter=2688, layers=6, heads=12, kv=12, batch=128, steps=9473, lr=0.02, adam_lr=0.008, eps=1e-20, momentum=0.95, schedule="linear", decay=0.8, warmup=0, max_grad_norm=1.0, ref_c4_en_bpb=None),
    "300m": dict(hidden=768, inter=2688, layers=12, heads=12, kv=12, batch=128, steps=11444, lr=0.01, adam_lr=0.002, eps=1e-15, momentum=0.98, schedule="cosine", decay=None, warmup=1000, max_grad_norm=1.0, ref_c4_en_bpb=1.05602),
    "520m": dict(hidden=1024, inter=3584, layers=24, heads=16, kv=8, batch=256, steps=9918, lr=0.01, adam_lr=0.002, eps=1e-15, momentum=0.98, schedule="cosine", decay=None, warmup=1000, max_grad_norm=1.0, ref_c4_en_bpb=0.98824),
    "1_2b": dict(hidden=2048, inter=7168, layers=16, heads=16, kv=8, batch=256, steps=22888, lr=0.01, adam_lr=0.0015, eps=1e-15, momentum=0.98, schedule="cosine", decay=None, warmup=1000, max_grad_norm=2.0, ref_c4_en_bpb=0.92731),
}
# At 64 sequences per 80 GB GPU, 1_2b fails a 44.6 GiB allocation after a few steps (A100 smoke 13851002) and 520m a
# 35.5 GiB one at step ~115 (H100 13852139, after a 40-step smoke had passed); two microbatches per step keep the batch
# math and fit. 130m/300m run one microbatch as the originals did.
PER_DEVICE_PARALLELISM = {"520m": 32, "1_2b": 32}


def _run_size(config: TrainLmOnPodConfig) -> None:
    env = resolve_training_env(config.env_vars, config.resources)
    remote(run_levanter_train_lm, resources=config.resources, env_vars=env)(dataclasses.replace(config, env_vars=env))


def muonh_qwen3_run(size: str) -> ArtifactStep[LevanterCheckpoint]:
    s = SIZES[size]
    eval_every = EVAL_EVERY
    if TPP != 20:   # before the vocabulary ratio: the same text, TPP/20 times as long
        s = dict(s, steps=round(s["steps"] * TPP / 20))
        eval_every = EVAL_EVERY * max(1, round(TPP / 40))
    if VOCAB_NAME:
        s = dict(s, steps=round(s["steps"] * _vocab_ratio(VOCAB_K)))   # fixed text: more steps for the same text
        # bytes (4.7x the steps): evaluate every round(ratio) x EVAL_EVERY steps, about as often per text as the Marin
        # tokenizer's runs; ratios below 1.5 (64K-8K) keep EVAL_EVERY
        eval_every = max(eval_every, EVAL_EVERY * max(1, round(_vocab_ratio(VOCAB_K))))
    if BATCH or SEQ_LEN != 4096:   # the same tokens in steps of BATCH x SEQ_LEN
        b = BATCH or s["batch"]
        s = dict(s, batch=b, steps=round(s["steps"] * s["batch"] * 4096 / (b * SEQ_LEN)))
    variant_tags = (
        (f"-fbt{FEEDBACK_PASSES}" if VARIANT == "fbt" else "")
        + ("-fp8" if PRECISION == "fp8" else "")
        + ("-tied" if TIE else "")
        + ("-ffnattn" if FFN_AS_ATTN else "")
        + (f"-gau{'' if GAU_EXP == 2 else f'-e{GAU_EXP}d'}" if ARCH == "gau" else "")
        + (f"-mhgau{MHGAU_HEADS}x{MHGAU_HEAD_DIM}" if ARCH == "mhgau" else "")
        + (f"-l{MHGAU_LAYERS}" if MHGAU_LAYERS is not None else "")
        + (f"-h{GAU_HIDDEN_DIM}" if GAU_HIDDEN_DIM is not None else "")
        + (f"-mh{GAU_HEADS}" if GAU_HEADS != 1 else "")
        + ("-relu2" if GAU_ATTN_FN == "relu2" else "")
        + ("-lmtool" if LOSS_MASK == "tool" else "")
        + ("" if HYBRID_NORM else "-nopost")
    )
    if VARIANT == "fbt":
        variant_tags += ("-nonoise" if FBT_NOISE == 0 else "") + ("-res" if FBT_RESIDUAL else "")
        variant_tags += ("-lw" if FBT_LAYERWISE else "") + ("-noin" if not FBT_INPUT else "") + (f"-ml{FBT_INPUT_LAYERS}" if FBT_INPUT_LAYERS > 1 else "")
        variant_tags += f"-am{FBT_ALPHA_MULT:g}" if FBT_ALPHA_MULT != 1 else ""
    # Mirrored by the SUFFIX case in scripts/della/muonh_qwen3_smoke.sbatch; pass weights in their shortest form (0.1, not 0.10).
    if VARIANT in ("twin", "twinsr"):
        variant_tags += f"-twin{TWIN_W:g}" + (f"o{TWIN_OFF}" if TWIN_OFF != 2 else "")
    if VARIANT in ("sr", "twinsr"):
        variant_tags += f"-sr{SR_GAMMA:g}w{SR_W:g}"
    if VARIANT == "pi":
        variant_tags += f"-pik{PI_K}w{PI_W:g}" + (f"t{PI_TAU:g}" if PI_TAU != 0.1 else "") + (f"n{PI_NEG}" if PI_NEG != 512 else "")
    if VARIANT == "eos":
        variant_tags += f"-eosw{EOS_W:g}"
    if VARIANT == "ebm":
        variant_tags += f"-ebmr{EBM_RHO:g}w{EBM_W:g}" + (f"T{EBM_TEMP:g}" if EBM_TEMP != 1 else "") + (f"k{EBM_STEPS}" if EBM_STEPS != 1 else "") + (f"-adv{ADV_W:g}" if ADV_W > 0 else "")
    if VARIANT == "mtp":
        variant_tags += f"-mtpk{MTP_K}w{MTP_W:g}"
    if VARIANT == "swap":
        variant_tags += f"-sww{SWAP_W:g}" + (f"n{SWAP_SPANS}" if SWAP_SPANS != 1 else "") + (f"l{SWAP_MIN}-{SWAP_MAX}" if (SWAP_MIN, SWAP_MAX) != (16, 128) else "")
    if VARIANT in OV_VARIANTS:
        variant_tags += f"-ov{OV_M / 1e6:g}m" + (f"od{OV_OD_W:g}" if OV_OD_W != 0.1 else "") + (f"-oefreeze{OV_FREEZE_AT}" if OV_FREEZE_AT else "")
    if VARIANT in ("focal", "ovfocal"):
        variant_tags += f"-focal{FOCAL_GAMMA:g}"
    if VARIANT == "cv":
        variant_tags += f"-cv{CV_SIDE}{CV_K // 1000}k" + ("-sum" if CV_OUT_REDUCE == "sum" else "")
    if VARIANT == "fo":
        variant_tags += f"-fo{FO_K // 1000}k"
    if VARIANT == "fop":
        variant_tags += f"-fop{FO_K // 1000}kp{FOP_FROM_PASS}" + ("b" if FOP_BLOCK_NORM else "") + (f"-slow{FOP_SLOW:g}" if FOP_SLOW else "") + ("-in" if FOP_IN else "")
    if VARIANT == "fip":
        variant_tags += f"-fip{FO_K // 1000}kp{FOP_FROM_PASS}"
    if VARIANT == "lr":
        variant_tags += f"-lr{LR_RANK}"
    if VARIANT == "rm":
        variant_tags += f"-rm{RM_K // 1000}kp{RM_FROM_PASS}" + {"loss": "", "freeze": "f", "drop": "d"}[RM_MODE]
    if VARIANT == "cvr":
        variant_tags += f"-cv{CV_SIDE}{CV_K // 1000}k-res{CV_RES_SCALE:g}" + (f"-resfp{FOP_FROM_PASS}" if CVR_RES_FREEZE else "") + (f"-oslow{CVR_OUT_SLOW:g}" if CVR_OUT_SLOW else "")
    if VARIANT in ("cvd", "cvdflood"):
        variant_tags += f"-cvd{CV_K // 1000}k-p{CVD_P:g}" + (f"-rc{CVD_RATE_COUNT}" if CVD_RATE_COUNT else "") + (f"-m{CVD_MODE}" if CVD_MODE != "pieces" else "") + (f"-fp{CVD_FROM_PASS}" if CVD_FROM_PASS else "")
    if LAZY_EMBED_FROM_PASS:
        variant_tags += f"-lazyfp{LAZY_EMBED_FROM_PASS}"
    if EMBED_WD_PERIOD:
        variant_tags += f"-ewd{EMBED_WD_PERIOD:g}-fp{EMBED_WD_FROM_PASS}"
    if PEAK_LR_MULT:
        if not (PEAK_LR_MULT > 0 and OPT == "muonh"):
            raise ValueError(f"LR_MULT={LR_MULT} without LR_MULT_FROM_PASS: a factor > 0 on the MuonH recipe")
        s = dict(s, lr=s["lr"] * PEAK_LR_MULT, adam_lr=s["adam_lr"] * PEAK_LR_MULT)
        variant_tags += f"-lrx{PEAK_LR_MULT:g}"
    elif LR_MULT:
        variant_tags += f"-lrx{LR_MULT:g}-fp{LR_MULT_FROM_PASS}"
    if LR_SCHED == "wsd":
        variant_tags += f"-wsd{LR_DECAY:g}"
    if MIN_LR_RATIO:
        variant_tags += f"-minlr{MIN_LR_RATIO:g}"
    if LR_CYCLES:
        variant_tags += f"-cyc{LR_CYCLES}"
    if OPT == "muon":
        variant_tags += f"-muonwd{MUON_WD:g}"
        if MUON_LR_MULT != 1:
            variant_tags += f"-lrm{MUON_LR_MULT:g}"
    if DTP:
        variant_tags += f"-dtp{DTP:g}-fp{DTP_FROM_PASS}"
    if VARIANT == "inoise":
        variant_tags += f"-in{INOISE_MODE}{INOISE_P:g}" + (f"-r{INOISE_RAND_MAX // 1000}k" if INOISE_RAND_MAX else "") + (f"-fp{INOISE_FROM_PASS}" if INOISE_FROM_PASS else "")
    if VARIANT == "hnet":
        variant_tags += f"-hnet{HNET_ENC}x{HNET_DEC}n{HNET_N:g}" + ("" if HNET_ROUTE == HNetRoute.START else f"-r{HNET_ROUTE.value}")
        variant_tags += (f"-sm{HNET_SLOT_MARGIN:g}" if HNET_SLOT_MARGIN != 1.25 else "") + (f"-chfz{HNET_FREEZE_FROM_PASS}" if HNET_FREEZE_FROM_PASS else "")
        variant_tags += ("-nrg" if HNET_NO_ROUTE_GRAD else "") + ("-nores" if HNET_NO_RESIDUAL else "") + ("-noema" if HNET_NO_EMA else "") + ("-emastop" if HNET_EMA_STOP else "")
    if VARIANT == "drop":
        variant_tags += f"-drop{DROP_P:g}" + (f"-fp{DROP_FROM_PASS}" if DROP_FROM_PASS else "")
    if VARIANT == "unismooth":
        variant_tags += f"-us{US_EPS:g}-fp{US_FROM_PASS}"
    if VARIANT == "selfkd":
        variant_tags += f"-kd{KD_ALPHA:g}-fp{KD_FROM_PASS}"
    if VARIANT in ("flood", "cvdflood"):
        variant_tags += f"-fl{FL_F:g}-fp{FL_FROM_PASS}"
    if VARIANT in ("ovgram", "ovgram3", "ovgramss"):
        variant_tags += f"-odhash{OD_M / 1e6:g}m" + ("-o23" if VARIANT == "ovgram3" else "")
    if VARIANT in ("ss", "ovss", "ovgramss"):
        variant_tags += "-ss" + "-".join(f"{p // 1024}k{f:g}".replace("k0.", "k.") if p % 1024 == 0 else f"{p}p{f:g}".replace("p0.", "p.") for f, p in SS_SCHEDULE)
    if VARIANT == "dn":
        variant_tags += f"-dnr{EBM_RHO:g}w{DENOISE_W or 0.1:g}" + (f"T{EBM_TEMP:g}" if EBM_TEMP != 1 else "") + (f"k{EBM_STEPS}" if EBM_STEPS != 1 else "")
    elif VARIANT in OBJECTIVE_VARIANTS and DENOISE_W > 0:
        variant_tags += f"-dn{DENOISE_W:g}"
    if VARIANT in OBJECTIVE_VARIANTS and AUX_GATE:
        variant_tags += f"-g{AUX_GATE_HI:g}-{AUX_GATE_LO:g}"
    if VARIANT in OBJECTIVE_VARIANTS and AUX_LAYER >= 1:
        variant_tags += f"-L{AUX_LAYER}"
    if VARIANT in OBJECTIVE_VARIANTS and FREE_HEADS:
        variant_tags += "-fh"
    if VOCAB_K:
        variant_tags += "-bytes" if VOCAB_K == 256 else "-v512" if VOCAB_K == 512 else f"-v{VOCAB_K // 1000}k"
    elif VOCAB_SET:
        variant_tags += f"-{VOCAB_SET}"
    if TPP != 20:
        variant_tags += f"-tpp{TPP:g}"
    if DATA_EPOCHS > 0:
        variant_tags += f"-rep{DATA_EPOCHS:g}"
    if SYNTH_MIX or SYNTH_STAGES or SYNTH_LABEL:
        if not (bool(SYNTH_MIX) != bool(SYNTH_STAGES) and SYNTH_LABEL and SYNTH_LABEL.replace("_", "").isalnum()):
            raise ValueError("SYNTH_LABEL goes with exactly one of SYNTH_MIX and SYNTH_STAGES; the label is letters, digits and _")
        # SEQ_LEN / BATCH are allowed (owner 2026-11-27, the 32K-token agent runs): the same tokens per step and per run
        if VARIANT != "baseline" or DATA_EPOCHS or PASS_DATA or VOCAB_K or VOCAB_SET or INIT_FROM or TPP != 20:
            raise ValueError("SYNTH_MIX changes only the data: VARIANT=baseline, no DATA_EPOCHS, PASS_DATA, VOCAB_K, VOCAB_SET, INIT_FROM or TPP")
        _synth_mix_entries() if SYNTH_MIX else _synth_stage_entries()   # fail at the dry run, not at the data load
        variant_tags += f"-sd{SYNTH_LABEL}"
    if PASS_DATA:
        if DATA_EPOCHS != 8:
            raise ValueError("PASS_DATA builds the 8 passes of DATA_EPOCHS=8")
        variant_tags += f"-{PASS_DATA}"
        if VS_HEAD_RATE != 1:
            variant_tags += f"-hr{VS_HEAD_RATE:g}"
        if VS_HEAD_SCALE != 1:
            variant_tags += f"-hs{VS_HEAD_SCALE:g}"
        if PASS_DATA.startswith(("bpd", "rsplit", "vs")) and not SMOKE_STEPS:   # every pass of text: the cache's sequences in steps of batch
            s = dict(s, steps=_pass_data_meta(size)["sequences"] // s["batch"])
    if EMA_BETA > 0:
        variant_tags += f"-ema{EMA_BETA:g}"
    if SEQ_LEN != 4096:
        variant_tags += f"-sl{SEQ_LEN}"
    if BATCH:
        variant_tags += f"-b{BATCH}"
    if ROPE_THETA is not None:
        variant_tags += f"-rt{ROPE_THETA:g}"
    if SEED != 0:
        variant_tags += f"-s{SEED}"
    run_id = f"muonh-qwen3-{size}-della{NUM_GPUS}x{DEVICE_TAG}" + variant_tags + CPT_TAG + RUN_TAG + (f"-smoke{SMOKE_STEPS}" if SMOKE_STEPS else "")
    train = {fineweb_edu_10B_dataset(): 1.0}
    validation = [] if EVAL_SETS else list(paloma_datasets(tokenizer=marin_tokenizer).values())
    if VARIANT == "fbt":
        model_cls, model_extra = FullBandwidthQwen3Config, dict(
            feedback_passes=FEEDBACK_PASSES,
            feedback_noise=FBT_NOISE,
            feedback_residual=FBT_RESIDUAL,
            feedback_layerwise=FBT_LAYERWISE,
            feedback_input=FBT_INPUT,
            feedback_input_layers=FBT_INPUT_LAYERS,
            feedback_alpha_lr_mult=FBT_ALPHA_MULT,
        )
    elif VARIANT in OBJECTIVE_VARIANTS:
        model_cls, model_extra = ObjectiveQwen3Config, dict(
            twin=VARIANT in ("twin", "twinsr"),
            twin_weight=TWIN_W,
            twin_offset=TWIN_OFF,
            sr=VARIANT in ("sr", "twinsr"),
            sr_weight=SR_W,
            sr_gamma=SR_GAMMA,
            pi=VARIANT == "pi",
            pi_weight=PI_W,
            pi_k=PI_K,
            pi_tau=PI_TAU,
            pi_negatives=PI_NEG,
            eos=VARIANT == "eos",
            eos_weight=EOS_W,
            ebm=VARIANT == "ebm",
            ebm_weight=EBM_W,
            ebm_rho_max=EBM_RHO,
            ebm_temp=EBM_TEMP,
            ebm_steps=EBM_STEPS,
            denoise=VARIANT == "dn" or DENOISE_W > 0,
            denoise_weight=DENOISE_W or 0.1,
            adv=VARIANT == "ebm" and ADV_W > 0,
            adv_weight=ADV_W or 0.03,
            mtp=VARIANT == "mtp",
            mtp_weight=MTP_W,
            mtp_k=MTP_K,
            swap=VARIANT == "swap",
            swap_weight=SWAP_W,
            swap_spans=SWAP_SPANS,
            swap_min=SWAP_MIN,
            swap_max=SWAP_MAX,
            free_heads=FREE_HEADS,
            aux_layer=AUX_LAYER,
            aux_gate_hi=AUX_GATE_HI,
            aux_gate_lo=AUX_GATE_LO,
        )
    elif VARIANT == "ss":
        num_steps = SMOKE_STEPS or TOTAL_STEPS or s["steps"]
        model_cls, model_extra = SampledSoftmaxQwen3Config, dict(
            ss_candidates=tuple(p for _, p in SS_SCHEDULE),
            ss_stage_ends=tuple(round(f * num_steps) for f, _ in SS_SCHEDULE),
        )
    elif VARIANT == "focal":
        model_cls, model_extra = FocalQwen3Config, dict(focal_gamma=FOCAL_GAMMA)
    elif VARIANT == "cv":
        cv_map = f"{_PREFIX}/tokenizers/marin-small/v{CV_K}/expand_full.npz"
        if not os.path.exists(cv_map):
            raise FileNotFoundError(f"{cv_map} is missing: run small_vocab_tokenizer expansion-npz {CV_K} first")
        model_cls, model_extra = ComposedVocabQwen3Config, dict(cv_map=cv_map, cv_input=CV_SIDE in ("in", "both"), cv_output=CV_SIDE in ("out", "both"),
                                                               cv_output_reduce=CV_OUT_REDUCE)
    elif VARIANT == "fo":
        model_cls, model_extra = FrozenOutQwen3Config, dict(fo_k=FO_K)
    elif VARIANT == "lr":
        model_cls, model_extra = LowRankQwen3Config, dict(lr_rank=LR_RANK)
    elif VARIANT == "rm":
        if DATA_EPOCHS <= 0:
            raise ValueError("VARIANT=rm masks the later passes of a repeated run: set DATA_EPOCHS")
        model_cls, model_extra = RareTargetMaskQwen3Config, dict(rm_k=RM_K, rm_from_step=_rm_from_step(s), rm_drop=RM_MODE == "drop")
    elif VARIANT == "cvr":
        if CV_SIDE not in ("in", "both"):
            raise ValueError("VARIANT=cvr composes the input table (CV_SIDE=in) or both tables (CV_SIDE=both, follow-up K)")
        cv_map = f"{_PREFIX}/tokenizers/marin-small/v{CV_K}/expand_full.npz"
        if CV_SIDE == "both":
            model_cls, model_extra = ComposedBothResidualQwen3Config, dict(cv_map=cv_map, cv_input=True, cv_output=True, cv_res_scale=CV_RES_SCALE)
        else:
            model_cls, model_extra = ComposedResidualQwen3Config, dict(cv_map=cv_map, cv_input=True, cv_output=False, cv_res_scale=CV_RES_SCALE)
    elif VARIANT in ("cvd", "cvdflood"):
        if TIE:
            raise ValueError("VARIANT=cvd replaces input rows only: untied tables (TIE=0)")
        model_cls, model_extra = ComposedDropoutQwen3Config, dict(cvd_map=f"{_PREFIX}/tokenizers/marin-small/v{CV_K}/" + (f"expand_v{VOCAB_K // 1000}k.npz" if VOCAB_K else "expand_full.npz"), cvd_p=CVD_P, cvd_seed=SEED, cvd_mode=CVD_MODE,
                                                       **(dict(cvd_rate_count=CVD_RATE_COUNT, cvd_counts=f"{_PREFIX}/tokenizers/marin-small/subset_counts_{size}_v128k.npy") if CVD_RATE_COUNT else {}),
                                                       cvd_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (CVD_FROM_PASS - 1) if CVD_FROM_PASS else 0)
    elif VARIANT == "inoise":
        model_cls, model_extra = InputNoiseQwen3Config, dict(noise_p=INOISE_P, noise_mode=INOISE_MODE, noise_rand_max=INOISE_RAND_MAX,
                                                             noise_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (INOISE_FROM_PASS - 1) if INOISE_FROM_PASS else 0)
    elif VARIANT == "unismooth":
        if not (DATA_EPOCHS == 8 and 2 <= US_FROM_PASS <= 7 and 0 < US_EPS < 1 and VOCAB_K in (0, 8000) and not PASS_DATA.startswith(("bpd", "rsplit"))):
            raise ValueError(f"VARIANT=unismooth: DATA_EPOCHS=8, US_FROM_PASS 2..7, 0 < US_EPS < 1, VOCAB_K 0 or 8000, equal passes")
        counts = f"/scratch/gpfs/KARTHIKN/wc9403/project/marin/logs/vocab_token_losses/subset_counts_{VOCAB_K or 128000}.npy"
        if not os.path.exists(counts):
            raise FileNotFoundError(counts)
        model_cls, model_extra = UniSmoothQwen3Config, dict(us_eps=US_EPS, us_counts=counts,
                                                          us_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (US_FROM_PASS - 1))
    elif VARIANT == "selfkd":
        if not (DATA_EPOCHS == 8 and 2 <= KD_FROM_PASS <= 7 and 0 < KD_ALPHA <= 1 and not PASS_DATA.startswith(("bpd", "rsplit")) and not TIE and OPT == "muonh"):
            raise ValueError("VARIANT=selfkd: DATA_EPOCHS=8, KD_FROM_PASS 2..7, 0 < KD_ALPHA <= 1, equal passes, untied tables, MuonH")
        model_cls, model_extra = SelfKDQwen3Config, dict(kd_alpha=KD_ALPHA, kd_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (KD_FROM_PASS - 1))
    elif VARIANT == "flood":
        if not (DATA_EPOCHS == 8 and 2 <= FL_FROM_PASS <= 7 and 0 <= FL_F < 1 and VOCAB_K in (0, 32000, 8000) and PASS_DATA == "" and not TOTAL_STEPS):
            raise ValueError("VARIANT=flood: DATA_EPOCHS=8, FL_FROM_PASS 2..7, 0 <= FL_F < 1, VOCAB_K 0, 32000 or 8000, plain passes, default steps")
        level = f"/scratch/gpfs/KARTHIKN/wc9403/project/marin/logs/vocab_flood/level_{VOCAB_K or 128000}_f{FL_F:g}.npy"
        if not os.path.exists(level):
            raise FileNotFoundError(level)
        n_level = len(flood_levels(level))
        if not SMOKE_STEPS and n_level != s["steps"]:
            raise ValueError(f"{level}: {n_level} steps, the run has {s['steps']}")
        model_cls, model_extra = FloodQwen3Config, dict(fl_level=level, fl_from_step=round((SMOKE_STEPS or s["steps"]) / 8) * (FL_FROM_PASS - 1))
    elif VARIANT == "hnet":
        if VOCAB_K != 256 or ATTN_BACKEND == "fa4thd" or TIE:
            raise ValueError("VARIANT=hnet: VOCAB_K=256, ATTN_BACKEND fa4 or jax_flash, untied tables")
        model_cls, model_extra = HNetQwen3Config, dict(enc_layers=HNET_ENC, dec_layers=HNET_DEC, chunk_ratio=HNET_N, route=HNET_ROUTE,
                                                       slot_margin=HNET_SLOT_MARGIN, no_route_grad=HNET_NO_ROUTE_GRAD,
                                                       no_residual=HNET_NO_RESIDUAL, no_ema=HNET_NO_EMA, ema_stop_grad=HNET_EMA_STOP)
    elif VARIANT == "drop":
        model_cls, model_extra = ResidualDropoutQwen3Config, dict(drop_p=DROP_P,
                                                                  drop_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (DROP_FROM_PASS - 1) if DROP_FROM_PASS else 0)
    elif VARIANT in OV_VARIANTS:
        num_steps = SMOKE_STEPS or TOTAL_STEPS or s["steps"]
        model_cls, model_extra = OverVocabQwen3Config, dict(
            oe_m=OV_M,
            od_weight=OV_OD_W,
            focal_gamma=FOCAL_GAMMA if VARIANT == "ovfocal" else 0.0,
            ss_candidates=tuple(p for _, p in SS_SCHEDULE) if VARIANT in ("ovss", "ovgramss") else (),
            ss_stage_ends=tuple(round(f * num_steps) for f, _ in SS_SCHEDULE) if VARIANT in ("ovss", "ovgramss") else (),
            od_mode="hashed" if VARIANT in ("ovgram", "ovgram3", "ovgramss") else "product",
            od_orders=(2, 3) if VARIANT == "ovgram3" else (2,),
            od_m=OD_M,
            oe_freeze_step=OV_FREEZE_AT,
        )
    elif ARCH == "gau":
        gau_block = 1024 if SEQ_LEN % 1024 == 0 else (FLASH_BLOCK or 512)
        model_cls, model_extra = GauQwen3Config, dict(
            gau_expansion=GAU_EXP,
            gau_hidden_dim=GAU_HIDDEN_DIM,
            gau_query_key_dim=128,
            gau_attn_block_size=gau_block,
            gau_num_heads=GAU_HEADS,
            gau_attn_impl=GAU_ATTN_IMPL,
            gau_vsplit_chunk=GAU_VSPLIT,
            gau_max_segments=GAU_MAX_DOCS,
            gau_cudnn_own_vjp=GAU_CUDNN_OWN_VJP,
            gau_attn_fn=GAU_ATTN_FN,
        )
    elif ARCH == "mhgau":
        model_cls, model_extra = MhGauQwen3Config, {}
    else:
        model_cls, model_extra = (FfnAsAttnQwen3Config, {}) if FFN_AS_ATTN else (Qwen3Config, {})
    if VARIANT == "cvdflood":
        # owner popup 2026-10-26 ("128K 最好设置 + flood 0.5"): cvd's input rows and flood's loss in one model
        # (cvd_flood_qwen3.py); the level is the plain runs' one. A new order each pass (rs) is allowed here: the level is
        # a curve over steps, and a pass's order does not change its step.
        if not (DATA_EPOCHS == 8 and 2 <= FL_FROM_PASS <= 7 and 0 <= FL_F < 1 and not VOCAB_K and PASS_DATA in ("", "rs") and not TOTAL_STEPS):
            raise ValueError("VARIANT=cvdflood: DATA_EPOCHS=8, FL_FROM_PASS 2..7, 0 <= FL_F < 1, 128K, plain or rs passes, default steps")
        level = f"/scratch/gpfs/KARTHIKN/wc9403/project/marin/logs/vocab_flood/level_128000_f{FL_F:g}.npy"
        if not SMOKE_STEPS and len(flood_levels(level)) != s["steps"]:
            raise ValueError(f"{level}: {len(flood_levels(level))} steps, the run has {s['steps']}")
        model_cls = CvdFloodQwen3Config
        model_extra = dict(model_extra, fl_level=level, fl_from_step=round((SMOKE_STEPS or s["steps"]) / 8) * (FL_FROM_PASS - 1))
    if REMAT == "flash":
        model_extra = dict(model_extra, gradient_checkpointing=ScanCheckpointPolicy(save_block_internals=["flash_o", "flash_ell"]))
    elif REMAT == "none":
        model_extra = dict(model_extra, gradient_checkpointing=False)
    elif REMAT == "dots":
        model_extra = dict(model_extra, gradient_checkpointing=_DotsCheckpointPolicy())
    elif REMAT == "fdots":
        model_extra = dict(model_extra, gradient_checkpointing=_DotsCheckpointPolicy(save_block_internals=["flash_o", "flash_ell"]))
    elif REMAT == "fproj":
        model_extra = dict(model_extra, gradient_checkpointing=_ProjCheckpointPolicy(
            save_block_internals=["flash_o", "flash_ell"], mlp_dim=s["inter"]))
    elif REMAT in ("fgate", "fmlp", "fmlpo", "fmlpoa"):
        names = ["flash_o", "flash_ell", "mlp_gate"] + (["mlp_up", "mlp_gu"] if REMAT != "fgate" else []) + (["mlp_out"] if REMAT in ("fmlpo", "fmlpoa") else []) + (["attn_out"] if REMAT == "fmlpoa" else [])
        model_extra = dict(model_extra, gradient_checkpointing=ScanCheckpointPolicy(save_block_internals=names))
    if PASS_DATA.startswith("vs"):
        if VARIANT != "baseline" or VOCAB_K or DATA_EPOCHS != 8 or (TIE and _vs_schedule(size, s["batch"])["vs_ks"] != "128000"):
            raise ValueError("PASS_DATA=vs*: the plain 128K model at 8 passes; tied tables only when every row stays in the softmax")
        from experiments.references.vocab_shrink_qwen3 import VocabShrinkQwen3Config
        if (VS_HEAD_RATE != 1 or VS_HEAD_SCALE != 1) and (TIE or "," in _vs_schedule(size, s["batch"])["vs_ks"] or _vs_schedule(size, s["batch"])["vs_ks"] == "128000"):
            raise ValueError("VS_HEAD_RATE, VS_HEAD_SCALE: a run at one K below 128K, untied")
        model_cls, model_extra = VocabShrinkQwen3Config, dict(model_extra, **_vs_schedule(size, s["batch"]), vs_head_scale=VS_HEAD_SCALE)
    if TIE:
        model_extra = dict(model_extra, tie_word_embeddings=True)
    # SCAN_LAYERS=0 (speed test, 2026-10-26): the layers unrolled (BlockSeq) instead of one scan (Stacked): no copies of
    # the saved residuals into the stacked buffers (3% of the 128K step with fmlp, w350). A different parameter tree, so
    # not for a run that resumes from a scanned checkpoint.
    if os.environ.get("SCAN_LAYERS", "1") == "0":
        model_extra = dict(model_extra, scan_layers=False)
    model = model_cls(
        max_seq_len=SEQ_LEN,
        hidden_dim=s["hidden"],
        intermediate_dim=s["inter"],
        num_layers=(MHGAU_LAYERS or 2 * s["layers"]) if ARCH == "mhgau" else (2 * s["layers"]) if ARCH == "gau" else s["layers"],
        num_heads=MHGAU_HEADS if ARCH == "mhgau" else s["heads"],
        num_kv_heads=MHGAU_HEADS if ARCH == "mhgau" else s["kv"],
        **({"head_dim": MHGAU_HEAD_DIM} if ARCH == "mhgau" else {}),
        hybrid_norm=HYBRID_NORM,
        # No Transformer Engine on Della, so the GPU default (NVTE) would fall back to unfused O(S^2) attention.
        attn_backend={"fa4": AttentionBackend.FA4_CUTE, "fa4thd": AttentionBackend.FA4_THD}.get(ATTN_BACKEND, AttentionBackend.JAX_FLASH),
        **({"flash_attention_block_size": FLASH_BLOCK} if FLASH_BLOCK and ATTN_BACKEND == "jax_flash" else {}),
        **({"rope": DefaultRotaryEmbeddingsConfig(theta=ROPE_THETA)} if ROPE_THETA is not None else {}),
        **model_extra,
    )
    if VARIANT == "fip" and TIE:
        raise ValueError("VARIANT=fip freezes input rows only: untied tables (TIE=0)")
    if not 0 <= FOP_SLOW < 1:
        raise ValueError(f"FOP_SLOW={FOP_SLOW}: must lie in [0, 1)")
    if FOP_SLOW and not (VARIANT == "fop" and FOP_BLOCK_NORM):
        raise ValueError(f"FOP_SLOW={FOP_SLOW}: only with VARIANT=fop and FOP_BLOCK_NORM=1")
    if FOP_IN and not (VARIANT == "fop" and FOP_BLOCK_NORM and FOP_SLOW):
        raise ValueError("FOP_IN=1: only with VARIANT=fop, FOP_BLOCK_NORM=1 and FOP_SLOW > 0")
    if FOP_IN and TIE:
        raise ValueError("FOP_IN=1 freezes input rows apart from output rows: untied tables (TIE=0)")
    if CVR_RES_FREEZE and VARIANT != "cvr":
        raise ValueError("CVR_RES_FREEZE=1: only with VARIANT=cvr")
    if CVD_MODE != "pieces" and VARIANT not in ("cvd", "cvdflood"):
        raise ValueError(f"CVD_MODE={CVD_MODE}: only with VARIANT=cvd")
    if INOISE_FROM_PASS and not (VARIANT == "inoise" and DATA_EPOCHS == 8 and not PASS_DATA.startswith("bpd") and 2 <= INOISE_FROM_PASS <= 7):
        raise ValueError(f"INOISE_FROM_PASS={INOISE_FROM_PASS}: 2..7, only with VARIANT=inoise, DATA_EPOCHS=8 and equal passes (not bpd)")
    if DROP_FROM_PASS and not (VARIANT == "drop" and DATA_EPOCHS == 8 and not PASS_DATA.startswith("bpd") and 2 <= DROP_FROM_PASS <= 7):
        raise ValueError(f"DROP_FROM_PASS={DROP_FROM_PASS}: 2..7, only with VARIANT=drop, DATA_EPOCHS=8 and equal passes (not bpd); the full-data point is the tokenizer's own")
    if CVD_FROM_PASS and not (VARIANT == "cvd" and DATA_EPOCHS == 8 and not PASS_DATA.startswith("bpd") and 2 <= CVD_FROM_PASS <= 7):
        raise ValueError(f"CVD_FROM_PASS={CVD_FROM_PASS}: 2..7 (-fp8 would read as the fp8 precision tag), only with VARIANT=cvd, DATA_EPOCHS=8 and equal passes (not bpd); the full-data point is the baseline")
    if (FOP_IN or CVR_RES_FREEZE) and (PASS_DATA.startswith("bpd") or DATA_EPOCHS not in (0, 1, 8)):
        raise ValueError("FOP_IN / CVR_RES_FREEZE freeze at round(steps / 8): only with 8 equal passes or the full-data run")
    if CVR_OUT_SLOW and not (VARIANT == "cvr" and CV_SIDE == "in" and 0 < CVR_OUT_SLOW < 1 and not CVR_RES_FREEZE):
        raise ValueError(f"CVR_OUT_SLOW={CVR_OUT_SLOW}: in (0, 1), only with VARIANT=cvr, CV_SIDE=in and CVR_RES_FREEZE=0")
    if CVR_OUT_SLOW and FO_K != CV_K:
        raise ValueError(f"CVR_OUT_SLOW slows the output rows from FO_K={FO_K}: set it to CV_K={CV_K}, the composed table's K")
    if CVR_RES_FREEZE and CV_SIDE != "in":
        raise ValueError("CVR_RES_FREEZE=1 stops the input residuals only: CV_SIDE=in")
    if CVR_OUT_SLOW and (PASS_DATA.startswith("bpd") or DATA_EPOCHS not in (0, 1, 8)):
        raise ValueError("CVR_OUT_SLOW slows from round(steps / 8): only with 8 equal passes or the full-data run")
    if (VARIANT in ("fop", "fip") or CVR_RES_FREEZE or CVR_OUT_SLOW) and FOP_FROM_PASS < 2:
        raise ValueError(f"FOP_FROM_PASS={FOP_FROM_PASS}: the rows learn during pass 1, so 2 or later")
    opt_cls, opt_extra = MuonHConfig, {}
    if VARIANT == "fop":   # the pass length of the 8-pass run (max_train_batches), in the full-data run as well
        opt_cls, opt_extra = FreezeRowsMuonHConfig, dict(freeze_lo=FO_K, freeze_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (FOP_FROM_PASS - 1),
                                                         freeze_block_norm=FOP_BLOCK_NORM, freeze_rare_scale=FOP_SLOW, freeze_also_embed=FOP_IN)
    if VARIANT == "fip":   # the input rows, from the same update as fop
        opt_cls, opt_extra = FreezeRowsMuonHConfig, dict(freeze_lo=FO_K, freeze_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (FOP_FROM_PASS - 1),
                                                         freeze_table="embed")
    if CVR_RES_FREEZE:   # the residual rows, from the same update as fop
        opt_cls, opt_extra = FreezeRowsMuonHConfig, dict(freeze_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (FOP_FROM_PASS - 1),
                                                         freeze_table="res")
    if CVR_OUT_SLOW:   # the rare output rows of the cvr model, slowed as in G
        opt_cls, opt_extra = FreezeRowsMuonHConfig, dict(freeze_lo=FO_K, freeze_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (FOP_FROM_PASS - 1),
                                                         freeze_block_norm=True, freeze_rare_scale=CVR_OUT_SLOW)
    if LAZY_EMBED_FROM_PASS:
        if not (VARIANT == "baseline" and DATA_EPOCHS == 8 and not PASS_DATA.startswith("bpd") and 2 <= LAZY_EMBED_FROM_PASS <= 7):
            raise ValueError(f"LAZY_EMBED_FROM_PASS={LAZY_EMBED_FROM_PASS}: 2..7, only with VARIANT=baseline, DATA_EPOCHS=8 and equal passes")
        opt_cls, opt_extra = LazyEmbedMuonHConfig, dict(lazy_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (LAZY_EMBED_FROM_PASS - 1))
    if EMBED_WD_PERIOD:
        if not (VARIANT == "baseline" and DATA_EPOCHS == 8 and not PASS_DATA.startswith(("bpd", "rsplit")) and 2 <= EMBED_WD_FROM_PASS <= 7 and EMBED_WD_PERIOD > 0 and not LAZY_EMBED_FROM_PASS):
            raise ValueError(f"EMBED_WD_PERIOD={EMBED_WD_PERIOD}, EMBED_WD_FROM_PASS={EMBED_WD_FROM_PASS}: period > 0 and pass 2..7, only with VARIANT=baseline, DATA_EPOCHS=8, equal passes, no lazy embedding")
        per_pass = round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8)
        opt_cls, opt_extra = EmbedWDMuonHConfig, dict(ewd=1 / (s["adam_lr"] * per_pass * EMBED_WD_PERIOD), ewd_from_step=per_pass * (EMBED_WD_FROM_PASS - 1))
    one_of = [n for n, v in (("LAZY_EMBED_FROM_PASS", LAZY_EMBED_FROM_PASS), ("EMBED_WD_PERIOD", EMBED_WD_PERIOD), ("LR_MULT", LR_MULT), ("DTP", DTP)) if v]
    if len(one_of) > 1:
        raise ValueError(f"{one_of}: one optimizer change at a time")
    if CVD_RATE_COUNT and not (VARIANT == "cvd" and not VOCAB_K and CVD_RATE_COUNT > 0 and size == "300m"):
        raise ValueError(f"CVD_RATE_COUNT={CVD_RATE_COUNT}: > 0, only with VARIANT=cvd on the Marin tokenizer at 300m (the subset counts)")
    if LR_MULT and not PEAK_LR_MULT:
        # cvd (owner popup 2026-10-23, stacking the best setups with LR x2) keeps the plain MuonH optimizer, so the factor composes with it
        if not (VARIANT in ("baseline", "cvd") and opt_cls is MuonHConfig and DATA_EPOCHS in (0, 8) and not PASS_DATA.startswith(("bpd", "rsplit")) and 2 <= LR_MULT_FROM_PASS <= 7 and LR_MULT > 0):
            raise ValueError(f"LR_MULT={LR_MULT}, LR_MULT_FROM_PASS={LR_MULT_FROM_PASS}: factor > 0 and pass 2..7, only with VARIANT=baseline or cvd on the plain MuonH optimizer, unique tokens or DATA_EPOCHS=8 with equal passes")
        opt_cls, opt_extra = LrMultMuonHConfig, dict(lr_mult=LR_MULT, lr_mult_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (LR_MULT_FROM_PASS - 1))
    if DTP:
        if not (VARIANT == "baseline" and not VOCAB_K and DATA_EPOCHS == 8 and not PASS_DATA.startswith(("bpd", "rsplit")) and 2 <= DTP_FROM_PASS <= 7 and DTP > 0):
            raise ValueError(f"DTP={DTP}, DTP_FROM_PASS={DTP_FROM_PASS}: rate > 0 and pass 2..7, only with VARIANT=baseline on the Marin tokenizer, DATA_EPOCHS=8 and equal passes")
        opt_cls, opt_extra = DecayToPiecesMuonHConfig, dict(dtp_map=f"{_PREFIX}/tokenizers/marin-small/v{CV_K}/expand_full.npz", dtp=DTP,
                                                            dtp_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (DTP_FROM_PASS - 1))
    if VARIANT == "selfkd":   # MuonH on the student; the teacher takes the student's weights once, at the model's kd_from_step
        if opt_cls is not MuonHConfig:
            raise ValueError("VARIANT=selfkd: the plain MuonH optimizer only (no other optimizer change)")
        opt_cls, opt_extra = SelfKDMuonHConfig, dict(kd_from_step=model_extra["kd_from_step"])
    if HNET_FREEZE_FROM_PASS:   # the chunker stops at the pass length of the 8-pass run, in the unique-text run as well
        if opt_cls is not MuonHConfig or OPT != "muonh" or PASS_DATA.startswith(("bpd", "rsplit")) or DATA_EPOCHS not in (0, 1, 8):
            raise ValueError("HNET_FREEZE_FROM_PASS: the plain MuonH optimizer, unique tokens or 8 equal passes")
        opt_cls, opt_extra = FreezeChunkerMuonHConfig, dict(freeze_from_step=round((SMOKE_STEPS or TOTAL_STEPS or s["steps"]) / 8) * (HNET_FREEZE_FROM_PASS - 1))
    if PASS_DATA.startswith("vs") and not TIE:   # tied tables: every row stays in the softmax, so no cut and no head to step apart
        if opt_cls is not MuonHConfig or OPT != "muonh":
            raise ValueError("PASS_DATA=vs*: the plain MuonH optimizer")
        from experiments.references.vocab_shrink_qwen3 import VocabShrinkMuonHConfig
        _vs = _vs_schedule(size, s["batch"])
        opt_cls, opt_extra = VocabShrinkMuonHConfig, dict(vs_ks=_vs["vs_ks"], vs_steps=_vs["vs_steps"], vs_head_rate=VS_HEAD_RATE)
    if VARIANT == "rm" and RM_MODE != "loss":   # the rare rows stop at the step the mask starts
        opt_cls, opt_extra = FreezeRowsMuonHConfig, dict(freeze_lo=RM_K, freeze_from_step=_rm_from_step(s), freeze_block_norm=True)
    optimizer = opt_cls(
        learning_rate=s["lr"],
        adam_lr=s["adam_lr"],
        beta1=0.9,
        beta2=0.98,
        epsilon=s["eps"],
        momentum=s["momentum"],
        nesterov=True,
        backend_steps=5,
        muon_epsilon=1e-5,
        max_grad_norm=s["max_grad_norm"],
        # MuonH reads no weight decay (owner popup 2026-10-26, "只加注释"): its matrices and the AdamH head keep a fixed
        # norm, and the Adam group (embeddings, vectors) has no decay; the upstream recipe passes none either. The 0.1 only
        # reaches the logged config, so no note or page should describe these runs as using weight decay 0.1.
        weight_decay=0.1,
        lr_schedule="linear" if LR_SCHED == "wsd" else s["schedule"],
        decay=LR_DECAY if LR_SCHED == "wsd" else s["decay"],
        warmup=s["warmup"],
        min_lr_ratio=MIN_LR_RATIO,
        **({"cycles": LR_CYCLES, "rewarmup": 0.05} if LR_CYCLES else {}),
        # The originals ran the fixed (3.4445, -4.7750, 2.0315) iteration; main defaults to quintic coefficients.
        coefficient_type="simple",
        **opt_extra,
    )
    if OPT == "muon":
        if not (size == "300m" and VARIANT in ("baseline", "inoise", "drop") and opt_cls is MuonHConfig and not MIN_LR_RATIO and not LR_CYCLES and MUON_WD >= 0):
            raise ValueError("OPT=muon: the 300m Table 86 recipe, VARIANT baseline, inoise or drop (model-side only), LR_SCHED=wsd the only schedule knob")
        if float(os.environ.get("LEVANTER_NORM_GUARD", "0") or 0) > 0:
            raise ValueError("OPT=muon: set LEVANTER_NORM_GUARD=0 (the guard assumes MuonH's constant norms)")
        optimizer = MuonConfig(
            learning_rate=0.008 * MUON_LR_MULT,
            adam_lr=0.0024 * MUON_LR_MULT,
            beta1=0.8,
            beta2=0.98,
            epsilon=1e-15,
            momentum=0.98,
            nesterov=True,
            backend_steps=5,
            muon_epsilon=1e-5,
            max_grad_norm=1.0,
            weight_decay=MUON_WD,
            lr_schedule="linear",
            decay=LR_DECAY if LR_SCHED == "wsd" else 0.8,   # Table 86: linear over the last 80%; LR_SCHED=wsd: over the last LR_DECAY (2026-10-31)
            warmup=0,
            min_lr_ratio=0.0,
            coefficient_type="simple",   # as the MuonH runs here (the originals' fixed iteration)
        )

    def build_config(ctx: StepContext) -> TrainLmOnPodConfig:
        if VOCAB_NAME:
            data = _small_vocab_data(VOCAB_K, [d.name for d in train], [d.name for d in validation])
        else:
            data = dataclasses.replace(mixture(ctx, train, validation=validation, shuffle=True), permutation_type="linear")
        if SYNTH_MIX:
            data = _synth_mix_data(data, SMOKE_STEPS or TOTAL_STEPS or s["steps"])
        elif SYNTH_STAGES:
            data = _synth_stage_data(data, s["batch"])
        if EVAL_SETS:
            data = _replace_eval_sets(data, is_fingerprint=ctx.is_fingerprint)
        if DATA_EPOCHS > 0 and PASS_DATA:   # the 8 passes come pre-built: read the cache in order
            names = [d.name for d in train]   # train maps each dataset to its weight
            assert names == ["fineweb-edu-10B"], names
            name = names[0]
            data = dataclasses.replace(data, components={**data.components, name: _cache_component(_pass_data_dir(size) + "/train")},
                                       shuffle=False, max_train_batches=None)
            if PASS_DATA.startswith("vs") and _pass_data_meta(size)["eval_k"] != 128000:   # Paloma at the arm's K, in Marin ids
                _ek = _pass_data_meta(size)["eval_k"]
                data = dataclasses.replace(data, components={n: (_cache_component(f"{_PREFIX}/tokenized/paloma-v{_ek}m/{n.split('/', 1)[1].rsplit('-marin-tokenizer', 1)[0]}/validation") if n.startswith("paloma/") else c)
                                                             for n, c in data.components.items()})
        elif DATA_EPOCHS > 0:
            steps = SMOKE_STEPS or TOTAL_STEPS or s["steps"]
            data = dataclasses.replace(data, max_train_batches={d.name: round(steps / DATA_EPOCHS) for d in train})
        inner = train_lm.TrainLmConfig(
            data=data,
            trainer=TrainerConfig(
                **({"profiler": ProfilerConfig(enabled=True, start_step=int(PROFILE.split(":")[0]), num_steps=int(PROFILE.split(":")[1]), create_perfetto_trace=True, upload=XprofUploadConfig(enabled=False))} if PROFILE else {}),
                tracker=WandbConfig(
                    entity=os.environ.get("WANDB_ENTITY"),
                    project=os.environ.get("WANDB_PROJECT", "marin-della"),
                    group="muonh-qwen3-smoke" if SMOKE_STEPS else ("muonh-qwen3-fbt-della" if VARIANT == "fbt" else "muonh-qwen3-ss-della" if VARIANT == "ss" else "muonh-qwen3-ov-della" if VARIANT in OV_VARIANTS else "muonh-qwen3-focal-della" if VARIANT == "focal" else "muonh-qwen3-objective-della" if VARIANT in OBJECTIVE_VARIANTS else "muonh-qwen3-fp8-della" if PRECISION == "fp8" else "muonh-qwen3-della"),
                    tags=["speedrun", "muonh", "qwen3", size, f"della{NUM_GPUS}x{DEVICE_TAG}", {"fa4": "fa4_cute", "fa4thd": "fa4_thd"}.get(ATTN_BACKEND, "jax_flash"), *([f"fbt{FEEDBACK_PASSES}"] if VARIANT == "fbt" else []), PRECISION, *[t for t in variant_tags.split("-") if t], *(["cpt"] if INIT_FROM else []), *([f"remat-{REMAT}"] if REMAT != "full" else []), *([f"gau-attn-cudnn{GAU_VSPLIT}"] if GAU_ATTN_IMPL == "cudnn" else [])],
                ),
                initialize_from=INIT_FROM,
                allow_partial_checkpoint=INIT_FROM is not None,
                mp=jmp.get_policy("p=f32,c=bfloat16"),
                # FP8 replaces every Linear's dot_general with the delayed-scaling FP8 op (fwd e4m3, grads e5m2, f32 accumulate);
                # embeddings, norms, attention softmax and the loss stay in the bf16/f32 policy above.
                quantization=QuantizationConfig(fp8=True) if PRECISION == "fp8" else None,
                train_batch_size=s["batch"],
                per_device_parallelism=PDP or PER_DEVICE_PARALLELISM.get(size, -1),
                num_train_steps=SMOKE_STEPS or TOTAL_STEPS or s["steps"],
                steps_per_eval=(SMOKE_EVAL_EVERY or SMOKE_STEPS) if SMOKE_STEPS else eval_every,
                max_eval_batches=1 if SMOKE_STEPS and not SMOKE_FULL_EVAL else None,
                # OV checkpoints carry the n-gram tables with their Adam state (79 GB at 300m, 112 GB at 520m, ~227 GB at
                # 1_2b), so OV variants (a) keep no step-interval checkpoints (the KARTHIKN fileset was 96% full on
                # 2026-09-30) and (b) save the temporary (resume) checkpoint hourly: a save stalls training while it stages
                # to host (300m ov: ~70 s per save, ~11% of wall-clock at the 10-minute interval). The final checkpoint is
                # unchanged and training is unaffected; a killed job loses at most an hour.
                checkpointer=CheckpointerConfig(
                    save_interval=timedelta(seconds=SMOKE_CKPT_SECONDS) if SMOKE_STEPS and SMOKE_CKPT_SECONDS else timedelta(minutes=60 if VARIANT in OV_VARIANTS else 10),
                    # TPP != 20 (owner, 2026-10-11): no step-interval checkpoints either (~40 GB at TPP=200 otherwise);
                    # the final and the temporary (resume) checkpoints stay
                    keep=[] if VARIANT in OV_VARIANTS or TPP != 20 else [dict(every=10000)],
                ),
                mesh=MeshConfig(
                    # MESH=dp (speed test, 2026-10-26): plain data parallelism, every parameter replicated on each GPU and
                    # one gradient all-reduce, instead of FSDP over embed (all-gathers and reduce-scatters per layer)
                    axes={"data": 1, "replica": -1, "model": 1} if os.environ.get("MESH", "fsdp") == "dp" else {"data": -1, "replica": 1, "model": 1},
                    compute_mapping={
                        "token": (ResourceAxis.REPLICA_DCN, ResourceAxis.REPLICA, ResourceAxis.DATA),
                        "token_repeat": (ResourceAxis.REPLICA_DCN, ResourceAxis.REPLICA, ResourceAxis.DATA),
                        # ov: the hashed n-gram tables stay row-sharded in compute too (never all-gathered)
                        **({OV_ROWS: ResourceAxis.DATA} if VARIANT in OV_VARIANTS else {}),
                    },
                    **({"param_mapping": {"embed": "data", OV_ROWS: "data"}} if VARIANT in OV_VARIANTS else {}),
                ),
                seed=SEED,
                model_averaging=EmaModelAveragingConfig(beta=EMA_BETA) if EMA_BETA > 0 else None,
                allow_nondivisible_batch_size=True,
            ),
            train_seq_len=SEQ_LEN,
            model=model,
            optimizer=optimizer,
            z_loss_weight=0.0,
            data_seed=42,
            # No HF export: compute nodes cannot reach the Hub, and loading the tokenizer-only marin-tokenizer repo through
            # AutoTokenizer needs a config.json lookup that fails offline. The levanter checkpoint is the artifact.
            hf_save_steps=None,
        )
        return TrainLmOnPodConfig(
            train_config=inner,
            resources=ResourceConfig.with_gpu(DEVICE_TAG.upper(), count=NUM_GPUS),
            output_path=ctx.output_path,
            env_vars={"RUN_ID": run_id},
        )

    return ArtifactStep(
        name=f"speedrun/{run_id}",
        version=VERSION,
        artifact_type=LevanterCheckpoint,
        run=remote(_run_size, resources=ResourceConfig.with_cpu()),
        build_config=build_config,
        deps=(*train, *validation),
    )


def _start_memstats_thread(every: int) -> None:
    """Peak device memory, a P0 signal the trainer does not log: every `every` seconds (MEMSTATS_EVERY, default 600, 0
    turns it off) print the allocator stats reduced over the local devices, max for usage and peak, min for the limit.
    The first read waits one period so the trainer brings the backend up first."""
    import threading
    import time

    import jax

    def loop():
        while True:
            time.sleep(every)
            try:
                stats = [d.memory_stats() or {} for d in jax.local_devices()]
                red = {k: max(st.get(k, 0) for st in stats) for k in ("bytes_in_use", "peak_bytes_in_use", "largest_alloc_size")}
                red["largest_free_block_bytes"] = min(st.get("largest_free_block_bytes", 0) for st in stats)
                red["bytes_limit"] = min(st.get("bytes_limit", 0) for st in stats)
                print(f"MEMSTATS max-over-{len(stats)}-devices " + " ".join(f"{k}={v / 2**30:.2f}" for k, v in red.items()) + " GiB", flush=True)
            except Exception as e:  # diagnostics must never take the run down
                print(f"MEMSTATS error {e!r}", flush=True)

    threading.Thread(target=loop, daemon=True).start()


if __name__ == "__main__":
    if int(os.environ.get("MEMSTATS_EVERY", "600")) > 0 and os.environ.get("DRY_RUN") != "1":
        _start_memstats_thread(int(os.environ.get("MEMSTATS_EVERY", "600")))
    step = muonh_qwen3_run(os.environ["SIZE"])
    if os.environ.get("DRY_RUN") == "1":
        spec = lower(step)
        print("output:", spec.override_output_path or spec.name)
        print("deps:", len(spec.deps))
    else:
        run(step)
