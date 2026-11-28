"""Data of the page figure fig-bpb (open base models on frontier-LLM text): site/bpb_points.json, read by build_site.py.

    /scratch/gpfs/KARTHIKN/wc9403/project/marin/.venv/bin/python site/bpb_points.py

The numbers are those of analysis/figs_bpb103/bpb_status.py (same models, corpora, exclusion, Box-Cox grid, Theil-Sen
map and ticks): x = fineweb-edu BPB; panel A = mean BPB of the four synthetic pretraining corpora, panel B = mean BPB of
the agent-trace corpora; each y is mapped onto x so the points lie along y = x, and the y ticks are raw BPB at their
mapped positions. Only aggregate BPB per model is written, never text.
"""
import glob, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, theilslopes
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "llmtext"))
import common

SYN = ["cont", "reph", "rewr", "scratch"]
EXCLUDE = {"ibm-granite/granite-4.1-8b-base"}   # far off every other model (fineweb-edu BPB 1.07); owner 2026-11-27


def boxcox(v, lam):
    return np.log(v) if abs(lam) < 1e-9 else (v ** lam - 1) / lam


def linear_map(x, y):
    best = None
    for lam in np.arange(-3, 3.01, 0.25):
        g = boxcox(y, lam)
        b, a, _, _ = theilslopes(g, x)
        r = g - (a + b * x)
        score = np.median(np.abs(r - np.median(r))) / abs(b)
        if best is None or score < best[0]:
            best = (score, lam, a, b)
    _, lam, a, b = best
    return lam, (lambda v: (boxcox(np.asarray(v, float), lam) - a) / b)


def round_ticks(lo, hi, n=(4, 7)):
    for step in (0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0):
        t = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
        if n[0] <= len(t) <= n[1]:
            return [round(v, 4) for v in t]
    return [round(lo, 2), round(hi, 2)]


def main():
    req = set(common.discover_corpora(common.EVAL_DIR).keys())
    rows = []
    for f in sorted(glob.glob(str(common.RESULTS_DIR / "*.json"))):
        d = json.load(open(f)); c = d.get("corpora", {})
        if not req <= set(c) or d["model"] in EXCLUDE:
            continue
        agent = [k for k in c if "__" in k]
        rows.append((d["model"], c["fineweb-edu"]["corpus_bpb"], np.mean([c[k]["corpus_bpb"] for k in SYN]),
                     np.mean([c[k]["corpus_bpb"] for k in agent])))
    x = np.array([r[1] for r in rows])
    panels = []
    for key, j in (("synthetic", 2), ("agent", 3)):
        y = np.array([r[j] for r in rows])
        lam, m = linear_map(x, y)
        ym = m(y)
        lo = min(x.min(), ym.min()); hi = max(x.max(), ym.max()); pad = 0.06 * (hi - lo)
        lo, hi = lo - pad, hi + 0.30 * (hi - lo)
        raw = round_ticks(y.min() - 0.02, y.max() + 0.02)
        yt = [[round(float(m(v)), 5), f"{v:.2f}"] for v in raw if lo + 0.12 * (hi - lo) <= float(m(v)) <= hi]
        panels.append({"key": key, "rho": round(float(spearmanr(x, y)[0]), 4), "lambda": float(lam),
                       "lim": [round(float(lo), 5), round(float(hi), 5)],
                       "xticks": [[v, f"{v:.2f}"] for v in round_ticks(lo, hi)], "yticks": yt,
                       "pts": [[r[0], round(float(xi), 4), round(float(yi_m), 4), round(float(yi), 4)] for r, xi, yi_m, yi in zip(rows, x, ym, y)]})
        print(key, "models", len(rows), "rho", panels[-1]["rho"], "lambda", lam)
    out = {"n_models": len(rows), "n_list": len(common.load_model_list(common.MODELS_FILE)), "panels": panels}
    json.dump(out, open(HERE / "bpb_points.json", "w"), indent=1)


if __name__ == "__main__":
    main()
