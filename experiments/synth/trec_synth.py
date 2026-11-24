# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Training re-evaluation curve (TREC; Bergsma, Dey and Hestness 2025) of a synth-pretrain run, by source: the final
model's loss on the batches it trained on, in training order, with each sequence labelled by the component it came
from (synth-pretrain, owner popup 2026-11-24 「两个都做（推荐）」 after the TREC page).

The run's data settings come from the same environment as its training (SYNTH_MIX or SYNTH_STAGES, SYNTH_LABEL,
SYNTH_CAPS, SIZE); the stream is rebuilt as train_lm builds it, LmDataConfig.train_set(Pos, batch_schedule,
key=PRNGKey(data_seed)), so batch t is stream indices 128t .. 128t+127 (as experiments/references/trec_score.py on the
marin-trec branch). The component of index i is read from the MixtureDataset's block assignment, the same lookup its
get_batch makes. The model is the training config's own (same attention backend), loaded from CKPT/model.

    CKPT=<.../checkpoints/step-4958> OUT=<dir> SYNTH_...=<as the run> [SAMPLE=4 BLOCK=8] [STEPS=all|smoke]
    python -m experiments.synth.trec_synth

STEPS=smoke scores the last 12 and first 4 batches (with the schedule at lr 0 at the end, the last ones must match the
W&B train loss). SAMPLE=s scores blocks of BLOCK consecutive steps every s * BLOCK steps, plus the last BLOCK steps.
Writes OUT/<first step>.npz per chunk (step [n], seq_loss [n, B] summed nats, seq_weight [n, B], comp [n, B] codes) and
OUT/names.json (the component names in code order); a rerun skips the chunks present.
"""

import dataclasses
import glob
import json
import os
import time
from unittest import mock

os.environ.update(DRY_RUN="1", MEMSTATS_EVERY="0")
os.environ.setdefault("SIZE", "130m")

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jmp  # noqa: E402
import numpy as np  # noqa: E402

import haliax as hax  # noqa: E402
from haliax import Axis  # noqa: E402
from haliax.partitioning import ResourceAxis, round_axis_for_partitioning  # noqa: E402
from levanter.checkpoint import load_checkpoint  # noqa: E402
from levanter.data.loader import DataLoader  # noqa: E402
from levanter.data.mixture import MixtureDataset  # noqa: E402
from levanter.models.loss import maybe_fused_next_token_loss  # noqa: E402
from levanter.trainer import TrainerConfig  # noqa: E402
from levanter.utils.jax_utils import use_cpu_device  # noqa: E402
from levanter.utils.mesh import MeshConfig  # noqa: E402
from levanter.utils.tree_utils import inference_mode  # noqa: E402

from experiments.references import della_muonh_qwen3_scaling as scaling  # noqa: E402

CKPT, OUT_DIR = os.environ["CKPT"], os.environ["OUT"]
STEPS = os.environ.get("STEPS", "all")
SAMPLE, BLOCK = int(os.environ.get("SAMPLE", "1")), int(os.environ.get("BLOCK", "8"))
CHUNK = int(os.environ.get("CHUNK", "64"))
EVAL_BATCH = int(os.environ.get("EVAL_BATCH", "32"))


def find_mixture(ds):
    seen = 0
    while not isinstance(ds, MixtureDataset):
        nxt = getattr(ds, "dataset", None) or getattr(ds, "_dataset", None) or getattr(ds, "base", None)
        if nxt is None or seen > 20:
            raise TypeError(f"no MixtureDataset under {type(ds)}")
        ds, seen = nxt, seen + 1
    return ds


def components_of(mix, indices):
    out = np.empty(len(indices), dtype=np.int32)
    for k, idx in enumerate(indices):
        block_id = int(idx) // mix.block_size
        out[k] = int(mix._get_block(block_id)[int(idx) % mix.block_size]) >> 16
    return out


def main():
    tc = scaling.muonh_qwen3_run(os.environ["SIZE"]).build_config(mock.MagicMock()).train_config
    data, batch, total = tc.data, tc.trainer.train_batch_size, tc.trainer.num_train_steps
    # the executor resolves the fineweb-edu path and the tokenizer at run time; point them at the same prebuilt cache
    tok = os.path.dirname(glob.glob("/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface/hub/models--marin-community--marin-tokenizer/snapshots/*/tokenizer.json")[0])
    data = dataclasses.replace(data, tokenizer=tok, components={**data.components, "fineweb-edu-10B": scaling._cache_component(f"{scaling._PREFIX}/fineweb-edu-10B/2026.06.28/train")})
    Pos = Axis("position", tc.model.max_seq_len)
    named = data.train_set(Pos, tc.trainer.batch_schedule, key=jax.random.PRNGKey(tc.data_seed))
    mix = find_mixture(named)
    names = list(mix.dataset_index)
    if STEPS == "smoke":
        steps = np.r_[0:4, total - 12:total]
    else:
        steps = np.arange(total)
        if SAMPLE > 1:
            steps = np.union1d(steps[steps % (SAMPLE * BLOCK) < BLOCK], steps[-BLOCK:])
    chunks = [steps[i:i + CHUNK] for i in range(0, len(steps), CHUNK)]
    todo = [c for c in chunks if not os.path.exists(os.path.join(OUT_DIR, f"{c[0]:06d}.npz"))]
    print(f"{CKPT}: batch {batch}, {total} steps, components {names}; {len(steps)} batches in {len(chunks)} chunks, {len(todo)} to do", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(names, open(os.path.join(OUT_DIR, "names.json"), "w"))
    if not todo:
        return
    trainer = TrainerConfig(mp=jmp.get_policy("p=f32,c=bfloat16"), per_device_eval_parallelism=EVAL_BATCH,
                            mesh=MeshConfig(axes={"data": -1, "replica": 1, "model": 1},
                                            compute_mapping={"token": (ResourceAxis.REPLICA_DCN, ResourceAxis.REPLICA, ResourceAxis.DATA),
                                                             "token_repeat": (ResourceAxis.REPLICA_DCN, ResourceAxis.REPLICA, ResourceAxis.DATA)}))
    with trainer.use_device_mesh(), hax.axis_mapping(trainer.compute_axis_mapping):
        Vocab = round_axis_for_partitioning(Axis("vocab", len(data.the_tokenizer)), trainer.parameter_axis_mapping)
        t0 = time.time()
        with use_cpu_device():
            model = load_checkpoint(eqx.filter_eval_shape(tc.model.build, Vocab, key=jax.random.PRNGKey(0)), CKPT, subpath="model")
        model = inference_mode(hax.shard_with_axis_mapping(model, trainer.parameter_axis_mapping), True)
        print(f"loaded in {time.time() - t0:.0f}s", flush=True)
        mp = trainer.mp

        @hax.named_jit(axis_resources=trainer.compute_axis_mapping)
        def per_sequence(m, ex):
            m = mp.cast_to_compute(m)
            h = m.activations(ex.tokens, attn_mask=ex.attn_mask, key=None)
            loss = maybe_fused_next_token_loss(m.Pos, m.Embed, m.Vocab, h, m.get_lm_head(), ex.tokens, loss_weight=ex.loss_weight,
                                               reduction=None, reduction_axis=(), dtype=jnp.float32)
            return (loss.array * ex.loss_weight.array).sum(-1), ex.loss_weight.array.sum(-1)

        for c in todo:
            t1 = time.time()
            ls, ws = [], []
            for run in np.split(c, np.where(np.diff(c) != 1)[0] + 1):
                sub = named.slice_dataset(start_index=int(run[0]) * batch, end_index=int(run[-1] + 1) * batch)
                rl, rw = [], []
                for b in DataLoader(sub, trainer.EvalBatch, mesh=trainer.device_mesh, axis_resources=trainer.compute_axis_mapping):
                    l, w = per_sequence(model, b)
                    rl.append(np.asarray(jax.device_get(l)))
                    rw.append(np.asarray(jax.device_get(w)))
                n = len(run) * batch
                rl, rw = np.concatenate(rl), np.concatenate(rw)
                assert len(rl) >= n, (len(rl), n)
                ls.append(rl[:n].reshape(len(run), batch))
                ws.append(rw[:n].reshape(len(run), batch))
            seq_loss, seq_weight = np.concatenate(ls), np.concatenate(ws)
            comp = components_of(mix, (c[:, None] * batch + np.arange(batch)[None, :]).ravel()).reshape(len(c), batch)
            path = os.path.join(OUT_DIR, f"{c[0]:06d}.npz")
            np.savez(path + ".tmp.npz", ckpt=CKPT, step=c, total_steps=total, seq_loss=seq_loss, seq_weight=seq_weight, comp=comp,
                     seconds=time.time() - t1)
            os.replace(path + ".tmp.npz", path)
            mean = seq_loss.sum(1) / seq_weight.sum(1)
            share = {names[k]: round(float((comp == k).mean()), 3) for k in np.unique(comp)}
            print(f"steps {c[0]}-{c[-1]}: {(time.time() - t1) / len(c):.3f}s per batch, mean {mean.mean():.4f}, last {mean[-1]:.4f}, "
                  f"shares {share} ({time.time() - t0:.0f}s)", flush=True)
    print("done", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
