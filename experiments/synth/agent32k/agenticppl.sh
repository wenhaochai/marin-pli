#!/bin/bash
# Export finished synth-pretrain checkpoints to Hugging Face format (MarinQwen3ForCausalLM) and score them with the
# published AgenticPPL toolkit metrics via the Hugging Face transformers backend (no vLLM subprocesses,
# trust_remote_code=True).
#
# Groups (RUN_GROUP); each model is <name>: <checkpoint run> -> hf/<tag>, checkpoint override in brackets:
#   - agent1 (default): agentA  muonh-qwen3-130m-della4xh100-sdagentA-synth-full            -> agentA-baseline-130m [CKPT_A]
#                       agentB  ...-ffnattn-sdagentB-synth-full (--ffn-as-attn)            -> agentB-ffnattn-130m  [CKPT_B]
#   - agent2:           agentC1 ...-gau-h1024-sdagentC1-synth-full (--arch gau, e=1024)    -> agentC1-gau1024-130m [CKPT_C1]
#                       agentC2 ...-gau-h1200-sdagentC2-synth-full (--arch gau, e=1200)    -> agentC2-gau1200-130m [CKPT_C2]
#   - gau_all:          agentC1, agentC2 (as agent2), plus
#                       fwb12A  ...-sdfweblank12-synth-full (qwen3 baseline, w2957)        -> fwb12A-baseline-130m [CKPT_FWB12A]
#                       fwb12C1 ...-gau-h1024-sdfwb12C1-synth-full (--arch gau, e=1024)    -> fwb12C1-gau1024-130m [CKPT_FWB12C1]
#                       fwb12C2 ...-gau-h1200-sdfwb12C2-synth-full (--arch gau, e=1200)    -> fwb12C2-gau1200-130m [CKPT_FWB12C2]
#   - gau_iso:          agentC2iso ...-gau-h1200-sdagentC2iso-synth-iso (--arch gau, e=1200) -> agentC2iso-gau1200-130m [CKPT_C2ISO]
#                       fwb12C2iso ...-gau-h1200-sdfwb12C2iso-synth-iso (--arch gau, e=1200) -> fwb12C2iso-gau1200-130m [CKPT_FWB12C2ISO]
#                       (compute-matched C2: TOTAL_STEPS=3671, logs/plans/synth-gau-iso.txt)
#   - agent_all10:      the 10 agenttraces models: agentA, agentB, agentC1, agentC2 (step-4958), agentC2iso, and the 5
#                       GAU-2 runs (3671 steps, e=1200, step-3670; logs/plans/synth-gau-agent-{lr,mh,nopost}.txt):
#                       agentC2lr05   ...-gau-h1200-lrx0.5-sdagentC2lr05-synth-iso   -> agentC2lr05-gau1200-130m   [CKPT_C2LR05]
#                       agentC2lr20   ...-gau-h1200-lrx2-sdagentC2lr20-synth-iso     -> agentC2lr20-gau1200-130m   [CKPT_C2LR20]
#                       agentC2nopost muonh-qwen3-130m-della8xh100-gau-h1200-nopost-sdagentC2nopost-synth-iso (8 GPUs, same
#                                     batch; --no-hybrid-norm)                       -> agentC2nopost-gau1200-130m [CKPT_C2NOPOST]
#                       agentC2mh2    ...-gau-h1200-mh2-sdagentC2mh2-synth-iso (--gau-num-heads 2) -> agentC2mh2-gau1200-130m [CKPT_C2MH2]
#                       agentC2mh4    ...-gau-h1200-mh4-sdagentC2mh4-synth-iso (--gau-num-heads 4) -> agentC2mh4-gau1200-130m [CKPT_C2MH4]
#   - agent_all15:      agent_all10 plus 5 LR-sweep runs (logs/plans/synth-gau-agent-lr34.txt, synth-agentA-lr.txt):
#                       agentC2lr30     ...-gau-h1200-lrx3-sdagentC2lr30-synth-iso (step-3670) -> agentC2lr30-gau1200-130m [CKPT_C2LR30]
#                       agentC2lr40     ...-gau-h1200-lrx4-sdagentC2lr40-synth-iso (step-3670) -> agentC2lr40-gau1200-130m [CKPT_C2LR40]
#                       agentAlr05      ...-lrx0.5-sdagentAlr05-synth-full (qwen3, step-4958)   -> agentAlr05-baseline-130m [CKPT_ALR05]
#                       agentAlr20      ...-lrx2-sdagentAlr20-synth-full (qwen3, step-4958)     -> agentAlr20-baseline-130m [CKPT_ALR20]
#                       agentAlr20s3671 muonh-qwen3-130m-della8xh100-lrx2-sdagentAlr20s3671-synth-iso (qwen3, 8 GPUs, same
#                                       batch, step-3670)                                     -> agentAlr20s3671-baseline-130m [CKPT_ALR20S3671]
#   - agent32:          the 32K-token runs on agenttraces_chat (logs/plans/synth-32k.txt; SEQ_LEN=32768, BATCH=16,
#                       ROPE_THETA=500000; exported with --trained-max-seq-len 32768 --rope-theta 500000):
#                       agentA32    ...-lrx1-sdagentA32-sl32768-b16-rt500000-synth-32k (qwen3, step-4958)        -> agentA32-baseline-130m [CKPT_A32]
#                       agentA32lr2 ...-lrx2-sdagentA32lr2-sl32768-b16-rt500000-synth-32k (qwen3, LR x2, owner 2026-11-27;
#                                   step-4958)                                                                 -> agentA32lr2-baseline-130m [CKPT_A32LR2]
#                       agentG32    ...-gau-h1200-lrx2-sdagentG32-sl32768-b16-rt500000-synth-32k (step-4958)    -> agentG32-gau1200-130m [CKPT_G32]
#                       agentG32iso ...-gau-h1200-lrx2-sdagentG32iso-sl32768-b16-rt500000-synth-32k (2370 steps,
#                                   the FLOPs of agentA32; step-2369)                                          -> agentG32iso-gau1200-130m [CKPT_G32ISO]
#                       agentG32isolr1 ...-gau-h1200-lrx1-sdagentG32isolr1-sl32768-b16-rt500000-synth-32k (LR x1, 2370 steps;
#                                   step-2369)                                                                 -> agentG32isolr1-gau1200-130m [CKPT_G32ISOLR1]
#                       The combined report adds the 15 models of agent_all15 (4096-token runs on agenttraces).
# A checkpoint is the final step of its run under MARIN_PREFIX/speedrun: step-4958 for the 4959-step runs, step-3670 for
# the 3671-step -synth-iso runs. An unfinished run has no such checkpoint, so it is reported missing, not scored.
#
# Usage (GPU job via wq after the training jobs finish; do not run on login nodes):
#   RUN_GROUP=gau_all SPLIT=all bash /scratch/gpfs/KARTHIKN/wc9403/project/marin-synth-32k-cudnn/scripts/della/synth/agenticppl.sh
#
# Steps:
#   1. A model whose OUT_DIR/<tag>_<SPLIT>.json exists is skipped (FORCE_SCORE=1 rescores it), so a rerun only does
#      what is missing. A model with neither a result nor a checkpoint is reported, and the script exits 3 at the end.
#   2. The remaining models are exported on CPU, side by side (an existing export is reused unless FORCE_EXPORT=1).
#   3. PREFLIGHT_DOCS (default 2) real trajectories per model are scored; any failure stops the script before step 4.
#   4. Full scoring in waves: with PARALLEL=1, a wave holds up to MAX_WAVE models (default: GPUs / 2, at most 4) and
#      splits the visible GPUs evenly among them (8 GPUs: 2+2+2+2 for 4 models, 4+4 for 2, 8 for 1), so no GPU idles.
#   5. A report over the group's models, then a combined report over every result of REPORT_TAGS that exists.
set -euo pipefail
WT=/scratch/gpfs/KARTHIKN/wc9403/project/marin-synth-32k-cudnn
MARIN_PY=/scratch/gpfs/KARTHIKN/wc9403/project/marin/.venv/bin/python
TORCH_PY=/scratch/gpfs/KARTHIKN/wc9403/project/token-ppl/.venv/bin/python
AGENTICPPL_REPO=${AGENTICPPL_REPO:-/scratch/gpfs/KARTHIKN/wc9403/tools/AgenticPPL}
AGENTICPPL_DATA=${AGENTICPPL_DATA:-$AGENTICPPL_REPO/release}

cd "$WT"
source scripts/della/job_tmpdir.sh
if [ -z "${TMPDIR:-}" ]; then
  TMPDIR=$(mktemp -d -p /scratch/gpfs/KARTHIKN/wc9403/tmp "agenticppl_eval.XXXXXX")
  export TMPDIR
  trap 'rm -rf "$TMPDIR"' EXIT
fi
module load cudatoolkit/13.0 2>/dev/null || true

_pp=$WT; for d in "$WT"/lib/*/src; do _pp=$_pp:$d; done
export MARIN_PREFIX=${MARIN_PREFIX:-/scratch/gpfs/KARTHIKN/wc9403/marin_store_big}
export HF_HOME=/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface
export HF_HUB_CACHE=$HF_HOME/hub HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
export TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor XDG_CACHE_HOME=$TMPDIR/xdg
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$TMPDIR/vllm
export AGENTICPPL_REPO AGENTICPPL_DATA

RUN_GROUP=${RUN_GROUP:-agent1}
BACKEND=${BACKEND:-hf}
SIZE=${SIZE:-130m}
SPLIT=${SPLIT:-all}
DTYPE=${DTYPE:-bfloat16}
PARALLEL=${PARALLEL:-1}
WORKERS=${WORKERS:-0}
LM_HEAD_CHUNK=${LM_HEAD_CHUNK:-2048}
PREFLIGHT_DOCS=${PREFLIGHT_DOCS:-2}
PREFLIGHT_ONLY=${PREFLIGHT_ONLY:-0}
MAX_POS=${MAX_POS:-32768}
FORCE_EXPORT=${FORCE_EXPORT:-0}
FORCE_SCORE=${FORCE_SCORE:-0}
OUT_DIR=${OUT_DIR:-$MARIN_PREFIX/synth_analysis/agenticppl}
mkdir -p "$OUT_DIR/hf"

echo "code $(git -C "$WT" log --oneline -1 | cut -c1-80)"
echo "agenticppl $(git -C "$AGENTICPPL_REPO" log --oneline -1 | cut -c1-80)"
echo "group=$RUN_GROUP size=$SIZE backend=$BACKEND split=$SPLIT dtype=$DTYPE"
nvidia-smi -L 2>/dev/null || echo "No CUDA GPUs visible (CPU mode)"

FULL_FINAL_STEP=4958   # 4959 steps (the 130m recipe), 0-indexed
ISO_FINAL_STEP=3670    # 3671 steps (TOTAL_STEPS=3671, compute-matched C2)
ISO32_FINAL_STEP=2696  # 2697 steps (TOTAL_STEPS=2697: GAU e=1200 at the FLOPs of Qwen3 A at S=32768, causal attention counted as half the full map)
latest_ckpt() {   # $1 = run name under speedrun/, $2 = final step, $3 = training GPUs (default 4); prints the run's step-$2 checkpoint, or nothing
  ls -d "$MARIN_PREFIX/speedrun/muonh-qwen3-${SIZE}-della${3:-4}xh100-$1"/*/checkpoints/step-"$2" 2>/dev/null | tail -1 || true
}

NAMES=() TAGS=() FLAGS=() CKPTS=()
add_model() {   # name tag "export flags" checkpoint
  NAMES+=("$1"); TAGS+=("$2"); FLAGS+=("$3"); CKPTS+=("$4")
}
GAU1200="--arch gau --gau-hidden-dim 1200"
add_agent_ab() {
  add_model agentA "agentA-baseline-${SIZE}" "" "${CKPT_A:-$(latest_ckpt sdagentA-synth-full $FULL_FINAL_STEP)}"
  add_model agentB "agentB-ffnattn-${SIZE}" "--ffn-as-attn" "${CKPT_B:-$(latest_ckpt ffnattn-sdagentB-synth-full $FULL_FINAL_STEP)}"
}
add_agent_c() {
  add_model agentC1 "agentC1-gau1024-${SIZE}" "--arch gau --gau-hidden-dim 1024" "${CKPT_C1:-$(latest_ckpt gau-h1024-sdagentC1-synth-full $FULL_FINAL_STEP)}"
  add_model agentC2 "agentC2-gau1200-${SIZE}" "$GAU1200" "${CKPT_C2:-$(latest_ckpt gau-h1200-sdagentC2-synth-full $FULL_FINAL_STEP)}"
}
add_fwb12() {
  add_model fwb12A "fwb12A-baseline-${SIZE}" "--arch qwen3" "${CKPT_FWB12A:-$(latest_ckpt sdfweblank12-synth-full $FULL_FINAL_STEP)}"
  add_model fwb12C1 "fwb12C1-gau1024-${SIZE}" "--arch gau --gau-hidden-dim 1024" "${CKPT_FWB12C1:-$(latest_ckpt gau-h1024-sdfwb12C1-synth-full $FULL_FINAL_STEP)}"
  add_model fwb12C2 "fwb12C2-gau1200-${SIZE}" "$GAU1200" "${CKPT_FWB12C2:-$(latest_ckpt gau-h1200-sdfwb12C2-synth-full $FULL_FINAL_STEP)}"
}
add_agent_iso() {
  add_model agentC2iso "agentC2iso-gau1200-${SIZE}" "$GAU1200" "${CKPT_C2ISO:-$(latest_ckpt gau-h1200-sdagentC2iso-synth-iso $ISO_FINAL_STEP)}"
}
add_iso() {
  add_agent_iso
  add_model fwb12C2iso "fwb12C2iso-gau1200-${SIZE}" "$GAU1200" "${CKPT_FWB12C2ISO:-$(latest_ckpt gau-h1200-sdfwb12C2iso-synth-iso $ISO_FINAL_STEP)}"
}
add_agent_tune() {   # the 5 GAU-2 runs on agenttraces: LR x0.5, LR x2, no hybrid post-norm, 2 heads, 4 heads
  add_model agentC2lr05 "agentC2lr05-gau1200-${SIZE}" "$GAU1200" "${CKPT_C2LR05:-$(latest_ckpt gau-h1200-lrx0.5-sdagentC2lr05-synth-iso $ISO_FINAL_STEP)}"
  add_model agentC2lr20 "agentC2lr20-gau1200-${SIZE}" "$GAU1200" "${CKPT_C2LR20:-$(latest_ckpt gau-h1200-lrx2-sdagentC2lr20-synth-iso $ISO_FINAL_STEP)}"
  add_model agentC2nopost "agentC2nopost-gau1200-${SIZE}" "$GAU1200 --no-hybrid-norm" "${CKPT_C2NOPOST:-$(latest_ckpt gau-h1200-nopost-sdagentC2nopost-synth-iso $ISO_FINAL_STEP 8)}"
  add_model agentC2mh2 "agentC2mh2-gau1200-${SIZE}" "$GAU1200 --gau-num-heads 2" "${CKPT_C2MH2:-$(latest_ckpt gau-h1200-mh2-sdagentC2mh2-synth-iso $ISO_FINAL_STEP)}"
  add_model agentC2mh4 "agentC2mh4-gau1200-${SIZE}" "$GAU1200 --gau-num-heads 4" "${CKPT_C2MH4:-$(latest_ckpt gau-h1200-mh4-sdagentC2mh4-synth-iso $ISO_FINAL_STEP)}"
}
add_agent_lr() {   # the 5 LR-sweep runs on agenttraces: GAU C2-iso at LR x3, x4; Qwen3 A at LR x0.5, x2 (4959 steps), x2 (3671 steps)
  add_model agentC2lr30 "agentC2lr30-gau1200-${SIZE}" "$GAU1200" "${CKPT_C2LR30:-$(latest_ckpt gau-h1200-lrx3-sdagentC2lr30-synth-iso $ISO_FINAL_STEP)}"
  add_model agentC2lr40 "agentC2lr40-gau1200-${SIZE}" "$GAU1200" "${CKPT_C2LR40:-$(latest_ckpt gau-h1200-lrx4-sdagentC2lr40-synth-iso $ISO_FINAL_STEP)}"
  add_model agentAlr05 "agentAlr05-baseline-${SIZE}" "--arch qwen3" "${CKPT_ALR05:-$(latest_ckpt lrx0.5-sdagentAlr05-synth-full $FULL_FINAL_STEP)}"
  add_model agentAlr20 "agentAlr20-baseline-${SIZE}" "--arch qwen3" "${CKPT_ALR20:-$(latest_ckpt lrx2-sdagentAlr20-synth-full $FULL_FINAL_STEP)}"
  add_model agentAlr20s3671 "agentAlr20s3671-baseline-${SIZE}" "--arch qwen3" "${CKPT_ALR20S3671:-$(latest_ckpt lrx2-sdagentAlr20s3671-synth-iso $ISO_FINAL_STEP 8)}"
}
add_agent32() {   # the 3 runs at 32768 tokens per sequence, RoPE base 500000
  local r32="--trained-max-seq-len 32768 --rope-theta 500000" t32="sl32768-b16-rt500000-synth-32k"
  add_model agentA32 "agentA32-baseline-${SIZE}" "--arch qwen3 $r32" "${CKPT_A32:-$(latest_ckpt lrx1-sdagentA32-$t32 $FULL_FINAL_STEP)}"
  add_model agentA32lr2 "agentA32lr2-baseline-${SIZE}" "--arch qwen3 $r32" "${CKPT_A32LR2:-$(latest_ckpt lrx2-sdagentA32lr2-$t32 $FULL_FINAL_STEP)}"
  add_model agentG32 "agentG32-gau1200-${SIZE}" "$GAU1200 $r32" "${CKPT_G32:-$(latest_ckpt gau-h1200-lrx2-sdagentG32-$t32 $FULL_FINAL_STEP)}"
  add_model agentG32isolr1 "agentG32isolr1-gau1200-${SIZE}" "$GAU1200 $r32" "${CKPT_G32ISOLR1:-$(latest_ckpt gau-h1200-lrx1-sdagentG32isolr1-$t32 $ISO32_FINAL_STEP)}"
  add_model agentG32iso "agentG32iso-gau1200-${SIZE}" "$GAU1200 $r32" "${CKPT_G32ISO:-$(latest_ckpt gau-h1200-lrx2-sdagentG32iso-$t32 $ISO32_FINAL_STEP)}"
}
add_a32lr() {   # Qwen3 LR sweep at 32K on agenttraces_chat (w5395; x1 and x2 are agentA32 / agentA32lr2 of agent32)
  local r32="--trained-max-seq-len 32768 --rope-theta 500000" t32="sl32768-b16-rt500000-synth-32k" m
  for m in 0.5:05 1.5:15 3:30 4:40; do
    add_model "agentA32lr${m#*:}" "agentA32lr${m#*:}-baseline-${SIZE}" "--arch qwen3 $r32" "$(latest_ckpt "lrx${m%%:*}-sdagentA32lr${m#*:}-$t32" $FULL_FINAL_STEP)"
  done
}
add_af32lr() {   # Qwen3 LR sweep at 32K on agenttraces_chat_full (w5409: tool outputs uncapped)
  local r32="--trained-max-seq-len 32768 --rope-theta 500000" t32="sl32768-b16-rt500000-synth-32k" m
  for m in 0.5:05 1:10 1.5:15 2:20 3:30 4:40; do
    add_model "agentAF32lr${m#*:}" "agentAF32lr${m#*:}-baseline-${SIZE}" "--arch qwen3 $r32" "$(latest_ckpt "lrx${m%%:*}-sdagentAF32lr${m#*:}-$t32" $FULL_FINAL_STEP)"
  done
}
add_af32next() {   # w5453 on agenttraces_chat_full, 8 GPUs: the tool-output loss ablation and GAU cuDNN at LR x1/x2/x3 (2697 steps)
  local r32="--trained-max-seq-len 32768 --rope-theta 500000" t32="sl32768-b16-rt500000-synth-32k" m
  add_model agentAF32mask "agentAF32mask-baseline-${SIZE}" "--arch qwen3 $r32" "$(latest_ckpt "lmtool-lrx1-sdagentAF32mask-$t32" $FULL_FINAL_STEP 8)"
  for m in 1:10 2:20 3:30; do
    add_model "agentGF32iso${m#*:}" "agentGF32iso${m#*:}-gau1200-${SIZE}" "$GAU1200 $r32" "$(latest_ckpt "gau-h1200-lrx${m%%:*}-sdagentGF32iso${m#*:}-$t32" $ISO32_FINAL_STEP 8)"
  done
}
add_af32night() {   # overnight 2026-11-28 on agenttraces_chat_full, 8 GPUs: Qwen3 LR x0.25/x0.75, x1 seed 1, 300m; original GAU (relu2)
  local r32="--trained-max-seq-len 32768 --rope-theta 500000" t32="sl32768-b16-rt500000-synth-32k" m
  add_model agentAF32lr025 "agentAF32lr025-baseline-${SIZE}" "--arch qwen3 $r32" "$(latest_ckpt "lrx0.25-sdagentAF32lr025-$t32" $FULL_FINAL_STEP 8)"
  add_model agentAF32lr075 "agentAF32lr075-baseline-${SIZE}" "--arch qwen3 $r32" "$(latest_ckpt "lrx0.75-sdagentAF32lr075-$t32" $FULL_FINAL_STEP 8)"
  add_model agentAF32lr10s1 "agentAF32lr10s1-baseline-${SIZE}" "--arch qwen3 $r32" "$(latest_ckpt "lrx1-sdagentAF32lr10s1-sl32768-b16-rt500000-s1-synth-32k" $FULL_FINAL_STEP 8)"
  add_model agentA300F32 "agentA300F32-baseline-300m" "--arch qwen3 --size 300m $r32" \
    "$(ls -d "$MARIN_PREFIX"/speedrun/muonh-qwen3-300m-della8xh100-lrx1-sdagentA300F32-$t32/*/checkpoints/step-$FULL_FINAL_STEP 2>/dev/null | tail -1)"
  for m in 1:10 2:20; do
    add_model "agentRF32iso${m#*:}" "agentRF32iso${m#*:}-gau1200relu2-${SIZE}" "$GAU1200 --gau-attn-fn relu2 $r32" "$(latest_ckpt "gau-h1200-relu2-lrx${m%%:*}-sdagentRF32iso${m#*:}-$t32" $ISO32_FINAL_STEP 8)"
  done
}
add_a300lr() {   # 2026-11-28 on agenttraces_chat_full, 8 GPUs: Qwen3 300m at LR x0.5 and x2 (x1 is agentA300F32)
  local r32="--trained-max-seq-len 32768 --rope-theta 500000" t32="sl32768-b16-rt500000-synth-32k" m
  for m in 0.5:05 2:20; do
    add_model "agentA300F32lr${m#*:}" "agentA300F32lr${m#*:}-baseline-300m" "--arch qwen3 --size 300m $r32" \
      "$(ls -d "$MARIN_PREFIX"/speedrun/muonh-qwen3-300m-della8xh100-lrx${m%%:*}-sdagentA300F32lr${m#*:}-$t32/*/checkpoints/step-$FULL_FINAL_STEP 2>/dev/null | tail -1)"
  done
}
case "$RUN_GROUP" in
  agent1)
    add_agent_ab
    REPORT_TAGS=()
    ;;
  agent2)
    add_agent_c
    REPORT_TAGS=("agentA-baseline-${SIZE}" "agentB-ffnattn-${SIZE}")
    ;;
  gau_all)
    add_agent_c
    add_fwb12
    REPORT_TAGS=("agentA-baseline-${SIZE}" "agentB-ffnattn-${SIZE}")
    ;;
  gau_iso)
    add_iso
    REPORT_TAGS=("agentA-baseline-${SIZE}" "agentB-ffnattn-${SIZE}" "agentC1-gau1024-${SIZE}" "agentC2-gau1200-${SIZE}"
                 "fwb12A-baseline-${SIZE}" "fwb12C1-gau1024-${SIZE}" "fwb12C2-gau1200-${SIZE}")
    ;;
  agent_all10)
    add_agent_ab
    add_agent_c
    add_agent_iso
    add_agent_tune
    REPORT_TAGS=()
    ;;
  agent_all15)
    add_agent_ab
    add_agent_c
    add_agent_iso
    add_agent_tune
    add_agent_lr
    REPORT_TAGS=()
    ;;
  agent32)
    add_agent32
    REPORT_TAGS=("agentA-baseline-${SIZE}" "agentB-ffnattn-${SIZE}" "agentC1-gau1024-${SIZE}" "agentC2-gau1200-${SIZE}"
                 "agentC2iso-gau1200-${SIZE}" "agentC2lr05-gau1200-${SIZE}" "agentC2lr20-gau1200-${SIZE}"
                 "agentC2nopost-gau1200-${SIZE}" "agentC2mh2-gau1200-${SIZE}" "agentC2mh4-gau1200-${SIZE}"
                 "agentC2lr30-gau1200-${SIZE}" "agentC2lr40-gau1200-${SIZE}" "agentAlr05-baseline-${SIZE}"
                 "agentAlr20-baseline-${SIZE}" "agentAlr20s3671-baseline-${SIZE}")
    ;;
  a32lr)
    add_a32lr
    REPORT_TAGS=()
    ;;
  af32lr)
    add_af32lr
    REPORT_TAGS=()
    ;;
  af32night)
    add_af32night
    REPORT_TAGS=("agentAF32lr10-baseline-${SIZE}")
    ;;
  a300lr)
    add_a300lr
    REPORT_TAGS=("agentA300F32-baseline-300m")
    ;;
  af32next)
    add_af32next
    REPORT_TAGS=("agentAF32lr10-baseline-${SIZE}")
    ;;
  *)
    echo "ERROR: unknown RUN_GROUP=$RUN_GROUP (expected agent1, agent2, gau_all, gau_iso, agent_all10, agent_all15, agent32, a32lr or af32lr)" >&2
    exit 2
    ;;
esac
REPORT_TAGS+=("${TAGS[@]}")

TODO=()      # indices into NAMES that need scoring
MISSING=()   # names with neither a result nor a checkpoint
for i in "${!NAMES[@]}"; do
  res_json="$OUT_DIR/${TAGS[$i]}_${SPLIT}.json"
  if [ "$FORCE_SCORE" != "1" ] && [ -f "$res_json" ]; then
    echo "== ${NAMES[$i]}: result exists, skipping ($res_json)"
  elif [ -z "${CKPTS[$i]}" ]; then
    echo "== ${NAMES[$i]}: no final checkpoint found; skipping it (exit 3 at the end)" >&2
    MISSING+=("${NAMES[$i]}")
  else
    echo "== ${NAMES[$i]}: to score, checkpoint ${CKPTS[$i]}"
    TODO+=("$i")
  fi
done

export_one() {   # index
  local i=$1
  local hf_dir="$OUT_DIR/hf/${TAGS[$i]}"
  if [ "$FORCE_EXPORT" != "1" ] && [ -f "$hf_dir/model.safetensors" ] && [ -f "$hf_dir/config.json" ]; then
    echo "== Reusing existing HF export: $hf_dir"
    return 0
  fi
  echo "== Exporting ${TAGS[$i]} from ${CKPTS[$i]} -> $hf_dir"
  # shellcheck disable=SC2086  # FLAGS holds several CLI flags
  JAX_PLATFORMS=cpu PYTHONPATH="$_pp" "$MARIN_PY" -m experiments.synth.export_hf_synth \
    --ckpt "${CKPTS[$i]}" --size "$SIZE" ${FLAGS[$i]} \
    --dtype "$DTYPE" --max-position-embeddings "$MAX_POS" --out "$hf_dir" < /dev/null
}

run_score() {   # tag out_json max_total_docs workers
  local tag=$1 out_json=$2 max_total_docs=$3 workers_arg=$4
  local hf_dir="$OUT_DIR/hf/$tag"
  local extra_args=()
  if [ "$max_total_docs" -gt 0 ]; then
    extra_args+=(--max-total-docs "$max_total_docs" --require-picks)
  fi
  if [ "$workers_arg" -gt 0 ]; then
    extra_args+=(--workers "$workers_arg")
  fi
  echo "== Scoring $tag (backend=$BACKEND, split=$SPLIT, max_total_docs=$max_total_docs, dtype=$DTYPE, gpus=${CUDA_VISIBLE_DEVICES:-cpu})"
  if [ "$BACKEND" = "hf" ]; then
    PYTHONPATH="$WT:$AGENTICPPL_REPO" "$TORCH_PY" -m experiments.synth.agenticppl_synth \
      --backend hf --model "$hf_dir" --split "$SPLIT" --dtype "$DTYPE" \
      --data "$AGENTICPPL_DATA" --out "$out_json" \
      --lm-head-chunk "$LM_HEAD_CHUNK" --check-finite "${extra_args[@]}" < /dev/null
  else
    local tp_arg=$workers_arg
    [ "$tp_arg" -le 0 ] && tp_arg=1
    PYTHONPATH="$WT:$AGENTICPPL_REPO:$WT/experiments/synth/vllm_plugin" "$TORCH_PY" -m agenticppl score \
      --model "$hf_dir" --tp "$tp_arg" --split "$SPLIT" --dtype "$DTYPE" \
      --data "$AGENTICPPL_DATA" --out "$out_json" < /dev/null
  fi
}

run_score_isolated() {   # name tag devs out_json max_total_docs workers: own GPUs and caches
  local name=$1 tag=$2 devs=$3 out_json=$4 max_total_docs=$5 workers_arg=$6
  local sub_tmp="$TMPDIR/$name"
  mkdir -p "$sub_tmp/triton" "$sub_tmp/inductor" "$sub_tmp/xdg" "$sub_tmp/vllm" "$sub_tmp/nv"
  (
    export CUDA_VISIBLE_DEVICES="$devs"
    export TMPDIR="$sub_tmp"
    export TRITON_CACHE_DIR="$sub_tmp/triton"
    export TORCHINDUCTOR_CACHE_DIR="$sub_tmp/inductor"
    export XDG_CACHE_HOME="$sub_tmp/xdg"
    export VLLM_CACHE_ROOT="$sub_tmp/vllm"
    export CUDA_CACHE_PATH="$sub_tmp/nv"
    run_score "$tag" "$out_json" "$max_total_docs" "$workers_arg"
  )
}

DEVS=()
if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
  if [ -n "$CUDA_VISIBLE_DEVICES" ] && [ "$CUDA_VISIBLE_DEVICES" != "-1" ] && [ "$CUDA_VISIBLE_DEVICES" != "NoDevFiles" ]; then
    IFS=, read -r -a DEVS <<<"$CUDA_VISIBLE_DEVICES"
  fi
elif nvidia-smi -L >/dev/null 2>&1; then
  N_GPU=$(nvidia-smi -L | wc -l)
  for ((g=0; g<N_GPU; g++)); do DEVS+=("$g"); done
fi
NG=${#DEVS[@]}
MAX_WAVE=${MAX_WAVE:-$(( NG / 2 < 4 ? NG / 2 : 4 ))}
[ "$PARALLEL" = "1" ] && [ "$MAX_WAVE" -ge 1 ] || MAX_WAVE=1
[ "$NG" -gt 0 ] && [ "$MAX_WAVE" -gt "$NG" ] && MAX_WAVE=$NG

run_waves() {   # phase max_total_docs out_dir: score every TODO model, MAX_WAVE at a time, GPUs split evenly in a wave
  local phase=$1 max_total_docs=$2 out_dir=$3
  local n=${#TODO[@]} start=0
  while [ "$start" -lt "$n" ]; do
    local k=$(( n - start < MAX_WAVE ? n - start : MAX_WAVE ))
    local pids=() names=() logs=() first=0 j
    for ((j=0; j<k; j++)); do
      local i=${TODO[$((start + j))]}
      local out_json="$out_dir/${TAGS[$i]}_${SPLIT}.json" log="$out_dir/${NAMES[$i]}_${SPLIT}.log"
      names+=("${NAMES[$i]}"); logs+=("$log")
      if [ "$NG" -eq 0 ]; then
        run_score "${TAGS[$i]}" "$out_json" "$max_total_docs" "$WORKERS" > "$log" 2>&1 &
      else
        local size=$(( NG / k + (j < NG % k ? 1 : 0) ))
        local devs
        devs=$(IFS=,; echo "${DEVS[*]:$first:$size}")
        first=$(( first + size ))
        run_score_isolated "${phase}_${NAMES[$i]}" "${TAGS[$i]}" "$devs" "$out_json" "$max_total_docs" "$WORKERS" > "$log" 2>&1 &
      fi
      pids+=("$!")
    done
    echo "== ${phase} wave: ${names[*]} ($(date +%H:%M:%S))"
    local failed=()
    for ((j=0; j<k; j++)); do
      local rc=0
      wait "${pids[$j]}" || rc=$?
      cat "${logs[$j]}"
      [ "$rc" -eq 0 ] || failed+=("${names[$j]} rc=$rc")
    done
    if [ ${#failed[@]} -gt 0 ]; then
      echo "ERROR: ${phase} failed: ${failed[*]}" >&2
      return 1
    fi
    start=$(( start + k ))
  done
}

report() {   # title json...
  local title=$1; shift
  [ $# -gt 0 ] || return 0
  echo "== $title"
  PYTHONPATH="$AGENTICPPL_REPO" "$TORCH_PY" -m agenticppl report "$@" < /dev/null
}

if [ ${#TODO[@]} -gt 0 ]; then
  echo "== Exporting ${#TODO[@]} model(s) on CPU"
  export_pids=()
  for i in "${TODO[@]}"; do
    export_one "$i" > "$TMPDIR/export_${NAMES[$i]}.log" 2>&1 &
    export_pids+=("$!")
  done
  export_failed=()
  for j in "${!TODO[@]}"; do
    i=${TODO[$j]}; rc=0
    wait "${export_pids[$j]}" || rc=$?
    cat "$TMPDIR/export_${NAMES[$i]}.log"
    [ "$rc" -eq 0 ] || export_failed+=("${NAMES[$i]} rc=$rc")
  done
  if [ ${#export_failed[@]} -gt 0 ]; then
    echo "ERROR: export failed: ${export_failed[*]}" >&2
    exit 1
  fi

  if [ "$PREFLIGHT_DOCS" -gt 0 ] && [ "$BACKEND" = "hf" ]; then
    mkdir -p "$TMPDIR/preflight"
    echo "== Preflight check: scoring $PREFLIGHT_DOCS real trajectories per model"
    if ! run_waves preflight "$PREFLIGHT_DOCS" "$TMPDIR/preflight"; then
      echo "ERROR: $PREFLIGHT_DOCS-trajectory preflight check failed; stopping before full evaluation." >&2
      exit 1
    fi
    PREFLIGHT_RESULTS=()
    for i in "${TODO[@]}"; do PREFLIGHT_RESULTS+=("$TMPDIR/preflight/${TAGS[$i]}_${SPLIT}.json"); done
    report "Preflight AgenticPPL report" "${PREFLIGHT_RESULTS[@]}"
    echo "== Preflight check PASSED"
  fi

  if [ "$PREFLIGHT_ONLY" = "1" ]; then
    echo "== PREFLIGHT_ONLY=1 set; exiting after preflight check."
    exit 0
  fi

  echo "== Full AgenticPPL scoring (split=$SPLIT, ${#TODO[@]} model(s), up to $MAX_WAVE per wave over $NG GPU(s))"
  run_waves full 0 "$OUT_DIR"
fi

GROUP_RESULTS=() COMBINED=()
for t in "${TAGS[@]}"; do
  [ -f "$OUT_DIR/${t}_${SPLIT}.json" ] && GROUP_RESULTS+=("$OUT_DIR/${t}_${SPLIT}.json")
done
for t in "${REPORT_TAGS[@]}"; do
  [ -f "$OUT_DIR/${t}_${SPLIT}.json" ] && COMBINED+=("$OUT_DIR/${t}_${SPLIT}.json")
done
report "AgenticPPL report ($RUN_GROUP, ${#GROUP_RESULTS[@]} models)" "${GROUP_RESULTS[@]}"
if [ ${#COMBINED[@]} -gt ${#GROUP_RESULTS[@]} ]; then
  report "Combined AgenticPPL report (${#COMBINED[@]} models)" "${COMBINED[@]}"
fi

if [ ${#MISSING[@]} -gt 0 ]; then
  echo "ERROR: no checkpoint for: ${MISSING[*]}" >&2
  exit 3
fi
