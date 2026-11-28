#!/usr/bin/env python3
"""8-GPU dynamic worker pool for llmtext BPB evaluation.

Schedules one model per worker on disjoint GPU subsets from CUDA_VISIBLE_DEVICES:
- Priority 0: models complete in SHARED_HF_HOME (cached first).
- Priority 1: models with READY marker + complete snapshot in STAGE_HF_HOME.
- Models <= ~20B params run on 1 GPU; models > ~20B params run on 2 GPUs (auto-retries OOM
  with 2x GPUs up to 4 GPUs).
- Re-scans READY_DIR continuously while running so models staged during the job are picked up.
- Exit codes (designed for wq --partial):
    0   : every model in uncheatable_hf_ids.txt has a complete result or is in skipped.jsonl.
    98  : no cached or READY staged models remain right now, but unready models still exist
          (wq requeues after 30 min without counting the run as a failure).
    99  : wall-time margin reached while ready models still remain (wq requeues).
    143 : stopped by SIGTERM/SIGINT (wq requeues).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

STOP_SIGNAL: Optional[int] = None


def _on_signal(signum, _frame):
    global STOP_SIGNAL
    STOP_SIGNAL = signum
    print(f"[pool] received signal {signum}, stopping active workers", flush=True)


def parse_gpus() -> list[str]:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        gpus = [g.strip() for g in cvd.split(",") if g.strip()]
        if gpus:
            return gpus
    return [str(i) for i in range(8)]


def load_param_hints(audit_file: Path) -> dict[str, int]:
    hints: dict[str, int] = {}
    if not audit_file.is_file():
        return hints
    try:
        for r in json.loads(audit_file.read_text()):
            p = (r.get("remote") or {}).get("params")
            if isinstance(p, int) and p > 0:
                hints[r["repo_id"]] = p
    except Exception:
        pass
    return hints


def read_log_tail(log_path: Path, max_chars: int = 1200) -> str:
    try:
        data = log_path.read_text(errors="replace")
        return data[-max_chars:]
    except Exception:
        return ""


def is_oom_log(tail: str) -> bool:
    low = tail.lower()
    return (
        "outofmemoryerror" in low
        or "cuda out of memory" in low
        or "cublas_status_alloc_failed" in low
        or "hip out of memory" in low
    )


def wall_seconds_left(start_ts: float, max_runtime_s: int) -> Optional[float]:
    limits = []
    if max_runtime_s > 0:
        limits.append(max_runtime_s - (time.time() - start_ts))
    end_env = os.environ.get("SLURM_JOB_END_TIME", "").strip()
    if end_env.isdigit():
        limits.append(int(end_env) - time.time())
    return min(limits) if limits else None


def main():
    ap = argparse.ArgumentParser(description="Dynamic multi-GPU worker pool for llmtext BPB.")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--models-file", type=Path, default=common.MODELS_FILE)
    ap.add_argument("--eval-dir", type=Path, default=common.EVAL_DIR)
    ap.add_argument("--results-dir", type=Path, default=common.RESULTS_DIR)
    ap.add_argument("--skipped-file", type=Path, default=common.SKIPPED_FILE)
    ap.add_argument("--logs-dir", type=Path, default=common.LLMTEXT_DIR / "logs" / "models")
    ap.add_argument("--max-window", type=int, default=4096)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--limit", type=int, default=0, help="Optional per-corpus doc limit (smoke test).")
    ap.add_argument("--max-runtime-s", type=int, default=0, help="Optional soft runtime cap in seconds.")
    ap.add_argument("--margin-s", type=int, default=300, help="Stop starting new models with <margin-s left.")
    ap.add_argument("--poll-s", type=float, default=2.0)
    ap.add_argument("--wait-all-staged", type=int, default=1,
                    help="1: exit 98 at start while any model is still unstaged, so the job runs only when all are ready "
                         "(controller 2026-11-27: no idle GPUs while the stager is behind).")
    ap.add_argument("--idle-drain-s", type=int, default=1200,
                    help="Some GPU idle this long (nothing ready fits): stop launching, exit when the active models end "
                         "(w5126 host 18463048 was cancelled for idle GPUs on 2026-11-27).")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    all_gpus = parse_gpus()
    free_gpus = list(all_gpus)
    models = common.load_model_list(args.models_file)
    corpora = common.discover_corpora(args.eval_dir)
    required_corpora = set(corpora.keys())
    if not required_corpora:
        print(f"[pool] ERROR: no corpora found in {args.eval_dir}", flush=True)
        sys.exit(2)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir.mkdir(parents=True, exist_ok=True)
    param_hints = load_param_hints(common.AUDIT_FILE)
    score_script = Path(__file__).resolve().parent / "score_bpb.py"

    start_ts = time.time()
    active: dict[str, dict] = {}       # model_id -> {proc, gpus, log_path, log_fh, started_at, gpus_needed, source}
    override_gpus: dict[str, int] = {} # model_id -> escalated GPU count after OOM
    session_completed = 0
    session_skipped = 0
    idle_since = None                  # first poll with a free GPU and no launch since then
    idle_drain = False

    print(f"[pool] start: gpus={all_gpus} models={len(models)} corpora={sorted(required_corpora)} "
          f"window<={args.max_window} dtype={args.dtype}", flush=True)

    def terminate_active():
        for m, info in list(active.items()):
            try:
                info["proc"].terminate()
            except Exception:
                pass
        deadline = time.time() + 20.0
        for m, info in list(active.items()):
            rem = max(0.5, deadline - time.time())
            try:
                info["proc"].wait(timeout=rem)
            except subprocess.TimeoutExpired:
                try:
                    info["proc"].kill()
                    info["proc"].wait(timeout=5)
                except Exception:
                    pass
            try:
                info["log_fh"].close()
            except Exception:
                pass
        active.clear()

    while True:
        # 1. Reap finished subprocesses.
        for m in list(active.keys()):
            info = active[m]
            rc = info["proc"].poll()
            if rc is None:
                continue
            info["log_fh"].close()
            dt = time.time() - info["started_at"]
            for g in info["gpus"]:
                free_gpus.append(g)
            free_gpus.sort(key=lambda x: all_gpus.index(x))
            del active[m]

            if rc == 0 and common.result_is_complete(m, required_corpora, args.results_dir):
                session_completed += 1
                print(f"[pool] DONE    {m:50s} gpus={info['gpus']} src={info['source']} t={dt:.1f}s", flush=True)
            else:
                tail = read_log_tail(info["log_path"])
                if is_oom_log(tail) and info["gpus_needed"] < min(4, len(all_gpus)):
                    new_g = min(info["gpus_needed"] * 2, len(all_gpus))
                    override_gpus[m] = new_g
                    print(f"[pool] OOM     {m:50s} rc={rc} -> retry with {new_g} GPUs", flush=True)
                else:
                    reason = f"oom_{info['gpus_needed']}gpu" if is_oom_log(tail) else f"score_rc_{rc}"
                    err_line = " | ".join(l.strip() for l in tail.splitlines()[-4:] if l.strip())
                    common.record_skipped(m, stage="score", reason=reason, error=err_line,
                                          skipped_file=args.skipped_file)
                    session_skipped += 1
                    print(f"[pool] SKIP    {m:50s} rc={rc} reason={reason} err={err_line[:160]}", flush=True)

        if STOP_SIGNAL is not None:
            terminate_active()
            print(f"[pool] exiting 143 on signal {STOP_SIGNAL} (done_this_run={session_completed})", flush=True)
            sys.exit(143)

        # 2. Classify all 103 models.
        skipped = common.load_skipped(args.skipped_file)
        done_n = 0
        skip_n = 0
        ready_candidates = []  # (tier, -gpus_needed, weight_bytes, model_id, source, snap, gpus_needed)
        unready_n = 0

        for m in models:
            if m in active:
                continue
            if common.result_is_complete(m, required_corpora, args.results_dir):
                done_n += 1
                continue
            if m in skipped:
                skip_n += 1
                continue
            src, snap = common.find_model_source(m)
            if src is None or snap is None:
                unready_n += 1
                continue
            tier = 0 if src == "shared" else 1
            base_g = common.recommend_gpus(m, snap=snap, params=param_hints.get(m))
            gpus_needed = min(override_gpus.get(m, base_g), len(all_gpus))
            wbytes = common.snapshot_weight_bytes(snap)
            ready_candidates.append((tier, -gpus_needed, wbytes, m, src, snap, gpus_needed))

        ready_candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        if args.wait_all_staged and unready_n > 0 and session_completed == 0 and not active and not session_skipped:
            print(f"[pool] WAIT ALL STAGED: unready={unready_n} ready={len(ready_candidates)} done={done_n} skip={skip_n} "
                  f"-> exit 98", flush=True)
            sys.exit(98)

        # 3. Check wall-time margin before starting new models.
        rem_wall = wall_seconds_left(start_ts, args.max_runtime_s)
        draining = (rem_wall is not None and rem_wall < args.margin_s) or idle_drain

        # 4. Launch ready candidates onto free GPUs.
        if not draining and free_gpus and ready_candidates:
            launched_any = True
            while launched_any and free_gpus and ready_candidates:
                launched_any = False
                for idx, cand in enumerate(ready_candidates):
                    tier, _, wbytes, m, src, snap, gpus_needed = cand
                    if gpus_needed <= len(free_gpus):
                        assigned = [free_gpus.pop(0) for _ in range(gpus_needed)]
                        log_path = args.logs_dir / f"{common.slug_for(m)}.log"
                        log_fh = open(log_path, "a", encoding="utf-8")
                        log_fh.write(
                            f"\n=== START {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                            f"model={m} src={src} gpus={assigned} ===\n"
                        )
                        log_fh.flush()

                        env = os.environ.copy()
                        env["CUDA_VISIBLE_DEVICES"] = ",".join(assigned)
                        env["HF_HUB_OFFLINE"] = "1"
                        env["TRANSFORMERS_OFFLINE"] = "1"
                        env["TOKENIZERS_PARALLELISM"] = "false"

                        cmd = [
                            args.python, str(score_script),
                            "--model", m,
                            "--snapshot", str(snap),
                            "--eval-dir", str(args.eval_dir),
                            "--out", str(common.result_path_for(m, args.results_dir)),
                            "--max-window", str(args.max_window),
                            "--dtype", args.dtype,
                            "--device-map", "auto" if gpus_needed > 1 else "cuda:0",
                        ]
                        if args.limit:
                            cmd.extend(["--limit", str(args.limit)])

                        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
                        active[m] = {
                            "proc": proc,
                            "gpus": assigned,
                            "log_path": log_path,
                            "log_fh": log_fh,
                            "started_at": time.time(),
                            "gpus_needed": gpus_needed,
                            "source": src,
                        }
                        print(f"[pool] LAUNCH  {m:50s} gpus={assigned} src={src} "
                              f"w={wbytes/1e9:.1f}GB (done={done_n} skip={skip_n} active={len(active)} "
                              f"ready={len(ready_candidates)-1} unready={unready_n})", flush=True)
                        ready_candidates.pop(idx)
                        launched_any = True
                        break

        # 4b. Idle GPUs while waiting for the stager: drain after --idle-drain-s, so no GPU idles for long.
        if free_gpus and active and not idle_drain:
            idle_since = idle_since or time.time()
            if time.time() - idle_since > args.idle_drain_s:
                idle_drain = True
                print(f"[pool] IDLE DRAIN: {len(free_gpus)} GPU(s) idle {time.time() - idle_since:.0f}s, "
                      f"ready={len(ready_candidates)} unready={unready_n}; no new launches", flush=True)
        else:
            idle_since = None

        # 5. Exit condition when nothing is active.
        if not active:
            if draining:
                rc = 0 if (unready_n == 0 and not ready_candidates) else (99 if ready_candidates else 98)
                why = "idle drain" if idle_drain else f"wall-time margin reached (rem={rem_wall:.0f}s)"
                print(f"[pool] {why}: done={done_n} skip={skip_n} "
                      f"ready={len(ready_candidates)} unready={unready_n} -> exit {rc}", flush=True)
                sys.exit(rc)
            if not ready_candidates:
                if unready_n == 0:
                    print(f"[pool] ALL COMPLETE: done={done_n} skipped={skip_n} "
                          f"(this_run_done={session_completed}, this_run_skip={session_skipped}) -> exit 0",
                          flush=True)
                    sys.exit(0)
                else:
                    print(f"[pool] WAITING FOR STAGER: done={done_n} skipped={skip_n} unready={unready_n} "
                          f"(this_run_done={session_completed}, this_run_skip={session_skipped}) -> exit 98",
                          flush=True)
                    sys.exit(98)

        time.sleep(args.poll_s)


if __name__ == "__main__":
    main()
