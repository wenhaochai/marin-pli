#!/bin/bash
# TREC by source of finished synth-pretrain runs (experiments/synth/trec_synth.py; owner popup 2026-11-24 「两个都做（推荐）」):
# the runs of lane TREC_LANE in TREC_RUNS (lines "<lane> <SYNTH_LABEL> <SYNTH_MIX|SYNTH_STAGES> <value>"), one after
# another on this task's GPUs. Each run: a smoke (first 4 and last 12 batches; the last ones must match the W&B train
# loss), then every training batch. Output: MARIN_PREFIX/synth_analysis/trec/<label>/{smoke,all}; a rerun skips chunks done.
set -uo pipefail
WT=/scratch/gpfs/KARTHIKN/wc9403/project/marin-synth
PY=/scratch/gpfs/KARTHIKN/wc9403/project/marin/.venv/bin/python
cd $WT
source scripts/della/job_tmpdir.sh
_pp=$WT; for d in "$WT"/lib/*/src; do _pp=$_pp:$d; done; export PYTHONPATH=$_pp
export MARIN_PREFIX=/scratch/gpfs/KARTHIKN/wc9403/marin_store_big
export HF_HOME=/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export SIZE=${SIZE:-130m}
export XLA_PYTHON_CLIENT_MEM_FRACTION=${JOB_XLA_MEM_FRACTION:-0.9}
source scripts/della/speed_env.sh
export LEVANTER_FA4_THD_DOCS_PER_ROW=${LEVANTER_FA4_THD_DOCS_PER_ROW:-20}
echo "code $(git -C $WT log --oneline -1 | cut -c1-80)"
nvidia-smi -L
fail=0
while read -r lane label var value; do
  [ "$lane" = "$TREC_LANE" ] || continue
  ck=$(ls -d $MARIN_PREFIX/speedrun/muonh-qwen3-130m-della4xh100-sd$label-synth-full/*/checkpoints/step-4958 | tail -1)
  [ -d "$ck" ] || { echo "no checkpoint for $label"; fail=1; continue; }
  O=$MARIN_PREFIX/synth_analysis/trec/$label
  for steps in smoke all; do
    echo "== $label $steps $(date +%H:%M:%S)"
    env -u SYNTH_MIX -u SYNTH_STAGES SYNTH_LABEL=$label $var="$value" CKPT=$ck OUT=$O/$steps STEPS=$steps \
      $PY -m experiments.synth.trec_synth < /dev/null || { fail=1; break; }
  done
done < "$TREC_RUNS"
exit $fail
