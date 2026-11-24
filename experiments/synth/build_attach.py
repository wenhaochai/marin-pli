# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attach generated documents to natural ones, so that every BOS is followed by the start of a natural document
(synth-pretrain, the document-start test; owner popup 2026-11-24).

    python -m experiments.synth.build_attach --nat fweblank12 --nat-tokens 1949827072 --syn r1scratchfull4 --dst f1attach

On held-out fineweb-edu, the gain of ending training on natural text sits on the first tokens of a document, and each
kind of generated text starts its documents in its own way (titles, the middle of a sentence). This cache keeps the
tokens of a mix and changes only where the generated documents sit: natural document i (BOS + text + " " + EOS, read
in cache order from the first document until NAT_TOKENS) takes the generated documents floor(i S / N) to
floor((i + 1) S / N) - 1 of a fixed random order of all documents of the SYN caches, each joined after a blank line:
BOS + natural text + " " + "\\n\\n" + generated text + " " + ... + EOS. So a run reads the natural and the generated
tokens of the mix in one document stream and never meets a generated document right after BOS. The mixture reads this
cache alone. Writes MARIN_PREFIX/synth/DST/train and DST/stats.json.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
from levanter.store.cache import CacheMetadata, SerialCacheWriter, TreeCache
from tokenizers import Tokenizer

PREFIX = os.environ.get("MARIN_PREFIX", "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big")
TOKENIZER = glob.glob("/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface/hub/models--marin-community--marin-tokenizer/snapshots/*/tokenizer.json")[0]
BOS, EOS = 128000, 128001
EX = {"input_ids": np.zeros((0,), dtype=np.int32)}


def cache_path(name):
    if name == "fwe":
        return os.path.join(PREFIX, "fineweb-edu-10B", "2026.06.28", "train")
    return os.path.join(PREFIX, "synth", name, "train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nat", required=True, help="fwe or a synth cache name of natural text (fweblank12)")
    ap.add_argument("--nat-tokens", type=int, required=True)
    ap.add_argument("--syn", required=True, help="comma-separated generated caches")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8192)
    a = ap.parse_args()
    out = os.path.join(PREFIX, "synth", a.dst)
    if os.path.exists(os.path.join(out, "train")):
        raise SystemExit(f"{out}/train exists; pick a new name")
    t0 = time.time()
    nl = Tokenizer.from_file(TOKENIZER).encode("\n\n", add_special_tokens=False).ids
    syn = []
    for name in a.syn.split(","):
        c = TreeCache.load(cache_path(name), EX)
        for i0 in range(0, len(c), a.batch):
            for r in c.get_batch_sync(slice(i0, min(len(c), i0 + a.batch))):
                d = np.asarray(r["input_ids"], dtype=np.int32)
                assert d[0] == BOS and d[-1] == EOS, (name, d[:2], d[-2:])
                syn.append(d[1:-1])   # text + " "
        print(f"[{time.time() - t0:.0f} s] read {name}: {len(syn):,d} generated documents so far", flush=True)
    order = np.random.default_rng(a.seed).permutation(len(syn))
    S = len(syn)
    nat = TreeCache.load(cache_path(a.nat), EX)
    # the natural documents that reach NAT_TOKENS, counted first so the generated ones spread evenly over them
    lens, ntok = [], 0
    for i0 in range(0, len(nat), a.batch):
        for r in nat.get_batch_sync(slice(i0, min(len(nat), i0 + a.batch))):
            lens.append(len(r["input_ids"]))
            ntok += lens[-1]
            if ntok >= a.nat_tokens:
                break
        if ntok >= a.nat_tokens:
            break
    N = len(lens)
    print(f"[{time.time() - t0:.0f} s] {N:,d} natural documents, {ntok:,d} tokens; {S:,d} generated documents", flush=True)
    os.makedirs(out, exist_ok=True)
    n_tok = syn_tok = with_syn = 0
    nl = np.asarray(nl, dtype=np.int32)
    with SerialCacheWriter(os.path.join(out, "train"), EX, metadata=CacheMetadata.empty()) as w:
        i = 0
        for i0 in range(0, N, a.batch):
            rows = []
            for r in nat.get_batch_sync(slice(i0, min(N, i0 + a.batch))):
                d = np.asarray(r["input_ids"], dtype=np.int32)
                assert d[0] == BOS and d[-1] == EOS, (i, d[:2], d[-2:])
                parts = [d[:-1]]
                for j in order[(i * S) // N:((i + 1) * S) // N]:
                    parts += [nl, syn[j]]
                    syn_tok += len(syn[j])
                with_syn += len(parts) > 1
                parts.append(np.asarray([EOS], dtype=np.int32))
                new = np.concatenate(parts).astype(np.int32)
                rows.append({"input_ids": new})
                n_tok += len(new)
                i += 1
            w.write_batch(rows)
            if (i0 // a.batch) % 20 == 0:
                print(f"[{time.time() - t0:.0f} s] wrote {i:,d}/{N:,d} documents", flush=True)
    st = dict(name=a.dst, natural=a.nat, natural_documents=N, natural_tokens=ntok, generated=a.syn, generated_documents=S,
              generated_tokens_without_bos_eos=syn_tok, natural_documents_with_generated=with_syn, documents=N, tokens=n_tok,
              ending="space+eos", seed=a.seed, seconds=round(time.time() - t0))
    json.dump(st, open(os.path.join(out, "stats.json"), "w"), indent=1)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
