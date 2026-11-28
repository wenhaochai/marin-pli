#!/usr/bin/env python3
"""Exact bits-per-byte (BPB) scorer for one open base LM across all corpora in llmtext_eval/.

Formula (tokenizer-invariant):
    BPB(doc)    = ( sum_i NLL_nats(t_i | t_<i) ) / ( ln(2) * n_utf8_bytes(doc) )
    BPB(corpus) = ( sum_doc sum_i NLL_nats )     / ( ln(2) * sum_doc n_utf8_bytes )

Details:
- Reuses the rolling-window logic from kexue-ppl/src/bpb.py:
  window = min(model_max_ctx, --max-window) [default 4096], stride = window // 2.
- Each document is scored independently. When the tokenizer defines a bos_token_id,
  BOS is prepended as free context to the first window (first chunk capped to window - 1
  so total sequence length never exceeds model_max_ctx).
- Model weights loaded in bfloat16 (configurable); log-softmax / logsumexp computed in fp32
  only on scored positions.
- Resumable & incremental: saves llmtext/results/<slug>.json atomically after each corpus.
  If new corpora appear later (e.g., agent traces in llmtext_eval/ or llmtext_traces/),
  re-running scores only the missing corpora for that model.
- NEVER prints any document text.
"""
import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

LN2 = math.log(2.0)


def get_model_max_ctx(cfg, fallback: int = 4096) -> int:
    """Extract maximum sequence length from top-level or text_config."""
    candidates = []
    for obj in (cfg, getattr(cfg, "text_config", None)):
        if obj is None:
            continue
        for attr in ("max_position_embeddings", "n_positions", "seq_length", "max_seq_len", "max_sequence_length"):
            v = getattr(obj, attr, None)
            if isinstance(v, int) and v > 0:
                candidates.append(v)
    if not candidates:
        return fallback
    return min(candidates)


def resolve_bos_id(tok, cfg) -> Optional[int]:
    """Return tokenizer BOS token ID if explicitly defined, else None."""
    bos = getattr(tok, "bos_token_id", None)
    if isinstance(bos, int) and bos >= 0:
        return bos
    return None


def load_tokenizer_offline(model_path: str):
    """Load tokenizer offline, falling back to slow tokenizer if needed."""
    try:
        return AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    except Exception as e_fast:
        print(f"[bpb] fast tokenizer failed ({type(e_fast).__name__}: {str(e_fast)[:120]}), retrying use_fast=False",
              flush=True)
        return AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True, use_fast=False)


def load_model_offline(model_path: str, dtype: torch.dtype, device_map: str):
    """Load CausalLM or ImageTextToText (for multimodal base models like Mistral3/Gemma3/4/Qwen3.5)."""
    cfg = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    load_kwargs = dict(
        dtype=dtype,
        device_map=device_map,
        local_files_only=True,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    def _try_load(cls):
        try:
            return cls.from_pretrained(model_path, **load_kwargs)
        except TypeError:
            # Older custom remote code may expect torch_dtype instead of dtype
            kw = dict(load_kwargs)
            kw["torch_dtype"] = kw.pop("dtype")
            return cls.from_pretrained(model_path, **kw)

    archs = [a.lower() for a in (getattr(cfg, "architectures", None) or [])]
    prefer_vlm = (
        AutoModelForImageTextToText is not None
        and type(cfg) not in AutoModelForCausalLM._model_mapping
        and type(cfg) in AutoModelForImageTextToText._model_mapping
    )

    if prefer_vlm:
        model = _try_load(AutoModelForImageTextToText)
    else:
        try:
            model = _try_load(AutoModelForCausalLM)
        except ValueError as e:
            if AutoModelForImageTextToText is not None and (
                "Unrecognized configuration class" in str(e) or any("conditionalgeneration" in a for a in archs)
            ):
                print(f"[bpb] falling back to AutoModelForImageTextToText ({str(e)[:100]})", flush=True)
                model = _try_load(AutoModelForImageTextToText)
            else:
                raise

    model.eval()
    return cfg, model


def first_param_device(model) -> torch.device:
    """Return device for input_ids (embedding device when sharded with device_map='auto')."""
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
            dev = emb.weight.device
            if dev.type != "meta":
                return dev
    except Exception:
        pass
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def doc_nll_nats(model, tokenizer, bos: Optional[int], text: str, window: int, stride: int,
                 input_device: torch.device) -> tuple[float, int, int]:
    """Return (nll_nats, n_utf8_bytes, n_scored_tokens) for one document.

    Rolling window of at most `window` tokens advanced by `stride`. When `bos` is not None,
    the first window prepends BOS and caps its document chunk to `window - 1` so total length
    never exceeds `window` (safe for models whose max_position_embeddings == window).
    """
    n_bytes = len(text.encode("utf-8"))
    if n_bytes == 0:
        return 0.0, 0, 0
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    n_tok = len(ids)
    if n_tok == 0:
        return 0.0, n_bytes, 0

    total_nats = 0.0
    n_scored = 0
    prev_end = 0
    start = 0

    while start < n_tok:
        if start == 0 and bos is not None:
            end = min(start + max(1, window - 1), n_tok)
            chunk = ids[start:end]
            input_ids = [bos] + chunk
            ctx_offset = 1
        else:
            end = min(start + window, n_tok)
            chunk = ids[start:end]
            input_ids = chunk
            ctx_offset = 0

        inp = torch.tensor([input_ids], dtype=torch.long, device=input_device)
        with torch.inference_mode():
            try:
                out = model(input_ids=inp, use_cache=False)
            except TypeError:
                out = model(inp)
            logits = out.logits[0]  # (L, V) on lm_head device

        ldev = logits.device
        score_from = max(start, prev_end)
        ks_list = list(range(score_from - start, end - start))
        pred_list = [k - 1 + ctx_offset for k in ks_list]
        paired = [(k, pr) for k, pr in zip(ks_list, pred_list) if pr >= 0]

        if paired:
            pred_rows = torch.tensor([pr for _, pr in paired], dtype=torch.long, device=ldev)
            tgt = torch.tensor([chunk[k] for k, _ in paired], dtype=torch.long, device=ldev)
            sel = logits[pred_rows].float()  # (n, V) fp32
            lse = torch.logsumexp(sel, dim=-1)  # (n,)
            tok_nll = -(sel.gather(1, tgt[:, None]).squeeze(1) - lse)  # (n,) nats
            total_nats += float(tok_nll.sum().item())
            n_scored += len(paired)

        del logits, out, inp
        prev_end = end
        if end == n_tok:
            break
        start += stride

    return total_nats, n_bytes, n_scored


def score_corpus(model, tok, bos: Optional[int], docs: list[dict], window: int, stride: int,
                 input_device: torch.device, text_field: str, id_field: str) -> dict:
    per_doc = []
    sum_nats = 0.0
    sum_bytes = 0
    sum_tok = 0
    t0 = time.time()

    for i, d in enumerate(docs):
        text = d.get(text_field, "")
        if not text:
            continue
        nats, nbytes, ntok = doc_nll_nats(model, tok, bos, text, window, stride, input_device)
        if nbytes == 0 or ntok == 0:
            continue
        bits = nats / LN2
        bpb = bits / nbytes
        per_doc.append({
            "id": d.get(id_field, i),
            "bpb": bpb,
            "nll_nats": nats,
            "nll_bits": bits,
            "n_bytes": nbytes,
            "n_tokens": ntok,
        })
        sum_nats += nats
        sum_bytes += nbytes
        sum_tok += ntok
        if (i + 1) % 100 == 0:
            cur_bpb = (sum_nats / LN2) / sum_bytes
            print(f"    {i+1}/{len(docs)} corpus_bpb={cur_bpb:.4f} {(i+1)/(time.time()-t0):.1f} doc/s",
                  flush=True)

    sum_bits = sum_nats / LN2
    corpus_bpb = sum_bits / sum_bytes if sum_bytes else float("nan")
    doc_bpbs = [x["bpb"] for x in per_doc]
    mean_doc = sum(doc_bpbs) / len(doc_bpbs) if doc_bpbs else float("nan")
    med_doc = float(statistics.median(doc_bpbs)) if doc_bpbs else float("nan")
    return {
        "n_docs": len(per_doc),
        "sum_nll_nats": sum_nats,
        "sum_bits": sum_bits,
        "sum_bytes": sum_bytes,
        "sum_tokens": sum_tok,
        "corpus_bpb": corpus_bpb,
        "mean_doc_bpb": mean_doc,
        "median_doc_bpb": med_doc,
        "bytes_per_token": (sum_bytes / sum_tok) if sum_tok else float("nan"),
        "elapsed_s": round(time.time() - t0, 2),
        "per_doc": per_doc,
    }


def save_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description="Score one open LM's BPB across all corpora in llmtext_eval/.")
    ap.add_argument("--model", required=True, help="Canonical model ID from uncheatable_hf_ids.txt.")
    ap.add_argument("--snapshot", default="", help="Optional explicit local snapshot directory.")
    ap.add_argument("--eval-dir", type=Path, default=common.EVAL_DIR)
    ap.add_argument("--extra-dir", type=Path, action="append", default=[],
                    help="Optional extra JSONL dirs to score alongside --eval-dir.")
    ap.add_argument("--corpora", nargs="*", default=[],
                    help="Optional subset of corpus names to score (default: all discovered).")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (default: llmtext/results/<slug>.json).")
    ap.add_argument("--max-window", type=int, default=4096)
    ap.add_argument("--stride", type=int, default=0, help="Stride override (default: window // 2).")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device-map", default="auto", help="'auto' (default on CUDA), 'cuda:0', or 'cpu'.")
    ap.add_argument("--limit", type=int, default=0, help="Optional max docs per corpus (for smoke tests).")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_path = args.out or common.result_path_for(args.model)
    all_corpora = common.discover_corpora(args.eval_dir, args.extra_dir)
    if args.corpora:
        all_corpora = {k: all_corpora[k] for k in args.corpora if k in all_corpora}
    if not all_corpora:
        raise SystemExit(f"No corpora found in {args.eval_dir}")

    # Load existing result for resumability / incremental new corpora.
    existing = {}
    if out_path.is_file() and not args.overwrite:
        try:
            existing = json.loads(out_path.read_text())
        except Exception:
            existing = {}

    done_corpora = existing.get("corpora", {}) if isinstance(existing.get("corpora"), dict) else {}
    todo = {k: p for k, p in all_corpora.items()
            if k not in done_corpora or done_corpora[k].get("n_docs", 0) <= 0}

    if not todo:
        print(f"[bpb] {args.model}: all {len(all_corpora)} corpora already scored -> {out_path}", flush=True)
        return

    # Locate local snapshot offline.
    if args.snapshot:
        snap = Path(args.snapshot)
        source = "explicit"
    else:
        source, snap = common.find_model_source(args.model)
        if snap is None:
            raise SystemExit(f"Model not found locally (shared or staged READY): {args.model}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    device_map = args.device_map
    if not torch.cuda.is_available():
        device_map = "cpu"
    dtype = getattr(torch, args.dtype)

    t_load = time.time()
    print(f"[bpb] loading {args.model} ({source}: {snap}) dtype={args.dtype} device_map={device_map} "
          f"todo={list(todo.keys())}", flush=True)
    tok = load_tokenizer_offline(str(snap))
    cfg, model = load_model_offline(str(snap), dtype=dtype, device_map=device_map)
    in_dev = first_param_device(model)

    model_max_ctx = get_model_max_ctx(cfg, fallback=args.max_window)
    window = max(64, min(model_max_ctx, args.max_window))
    stride = args.stride if args.stride > 0 else max(32, window // 2)
    bos = resolve_bos_id(tok, cfg)
    load_s = round(time.time() - t_load, 2)
    print(f"[bpb] loaded in {load_s}s; type={getattr(cfg, 'model_type', None)} "
          f"max_ctx={model_max_ctx} window={window} stride={stride} bos={bos} in_dev={in_dev}", flush=True)

    result = {
        "model": args.model,
        "hf_repo_id": common.resolve_hf_repo(args.model),
        "slug": common.slug_for(args.model),
        "source": source,
        "model_type": getattr(cfg, "model_type", None),
        "architectures": getattr(cfg, "architectures", None),
        "model_max_ctx": model_max_ctx,
        "window": window,
        "stride": stride,
        "dtype": args.dtype,
        "bos_token_id": bos,
        "vocab_size": len(tok),
        "load_s": load_s,
        "limit": args.limit,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpora": dict(done_corpora),
    }

    for cname, cpath in todo.items():
        docs = [json.loads(line) for line in open(cpath, "r", encoding="utf-8") if line.strip()]
        if args.limit:
            docs = docs[:args.limit]
        print(f"[bpb] scoring {args.model} on {cname} ({len(docs)} docs)", flush=True)
        cres = score_corpus(model, tok, bos, docs, window, stride, in_dev, args.text_field, args.id_field)
        cres["corpus_path"] = str(cpath)
        result["corpora"][cname] = cres
        result["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save_atomic(out_path, result)
        print(f"[bpb] DONE {args.model} corpus={cname:12s} bpb={cres['corpus_bpb']:.4f} "
              f"mean_doc={cres['mean_doc_bpb']:.4f} b/tok={cres['bytes_per_token']:.2f} "
              f"n={cres['n_docs']} t={cres['elapsed_s']:.1f}s", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
