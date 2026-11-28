#!/usr/bin/env python3
"""Shared configuration, cache inspection, and state helpers for llmtext BPB evaluation."""
import fcntl
import json
import os
import re
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path("/scratch/gpfs/KARTHIKN/wc9403/project/synth-pretrain")
LLMTEXT_DIR = REPO_ROOT / "llmtext"
MODELS_FILE = Path("/scratch/gpfs/KARTHIKN/wc9403/project/ppl-bpb-survey/data/uncheatable_hf_ids.txt")

SHARED_HF_HOME = Path("/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface")
SHARED_HUB_DIR = SHARED_HF_HOME / "hub"

STAGE_ROOT = Path("/scratch/gpfs/KARTHIKN/wc9403/tmp/llmtext_stage")
STAGE_HF_HOME = STAGE_ROOT / "hf"
STAGE_HUB_DIR = STAGE_HF_HOME / "hub"
READY_DIR = STAGE_ROOT / "ready"

EVAL_DIR = Path("/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/synth_analysis/llmtext_eval")
TRACES_DIR = Path("/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/synth_analysis/llmtext_traces")

RESULTS_DIR = LLMTEXT_DIR / "results"
SKIPPED_FILE = LLMTEXT_DIR / "skipped.jsonl"
SKIPPED_LOCK = LLMTEXT_DIR / ".skipped.lock"
AUDIT_FILE = LLMTEXT_DIR / "model_audit.json"

# Explicit HuggingFace repo aliases for non-HF IDs in uncheatable_hf_ids.txt.
# LLM-Research/Meta-Llama-3.1-8B is a ModelScope mirror of meta-llama/Llama-3.1-8B (404 on HF),
# while meta-llama/Llama-3.1-8B is already cached completely in SHARED_HUB_DIR.
REPO_ALIASES = {
    "LLM-Research/Meta-Llama-3.1-8B": "meta-llama/Llama-3.1-8B",
}

# Models over ~20B parameters (or >42 GB bf16 weights) run across multiple GPUs.
SINGLE_GPU_MAX_PARAMS = 20_500_000_000
SINGLE_GPU_MAX_BF16_BYTES = 42_000_000_000


def slug_for(model_id: str) -> str:
    return model_id.replace("/", "__")


def resolve_hf_repo(model_id: str) -> str:
    return REPO_ALIASES.get(model_id, model_id)


def load_model_list(path: Path = MODELS_FILE) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.strip().startswith("#")]


def hub_repo_dir(hf_repo_id: str, hub_dir: Path) -> Path:
    return hub_dir / ("models--" + hf_repo_id.replace("/", "--"))


def discover_corpora(eval_dir: Path = EVAL_DIR, extra_dirs: Optional[list[Path]] = None) -> dict[str, Path]:
    """Return sorted {corpus_name: path} across eval_dir and any explicitly requested extra_dirs."""
    out: dict[str, Path] = {}
    dirs = [eval_dir]
    if extra_dirs:
        dirs.extend(extra_dirs)
    for d in dirs:
        if not d or not d.exists():
            continue
        for p in sorted(d.glob("*.jsonl")):
            if p.stem not in out:
                out[p.stem] = p
    return out


def find_complete_snapshot(hf_repo_id: str, hub_dir: Path) -> Optional[Path]:
    """Return snapshot Path if hub_dir holds a complete model (config + all weight shards), else None."""
    d = hub_repo_dir(hf_repo_id, hub_dir)
    snaps_dir = d / "snapshots"
    if not snaps_dir.exists():
        return None

    snap = None
    ref_main = d / "refs" / "main"
    if ref_main.exists():
        rev = ref_main.read_text().strip()
        cand = snaps_dir / rev
        if cand.is_dir():
            snap = cand
    if snap is None:
        snaps = sorted([p for p in snaps_dir.iterdir() if p.is_dir()],
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if snaps:
            snap = snaps[0]
    if snap is None:
        return None

    if not (snap / "config.json").is_file():
        return None

    # Check safetensors index or single safetensors file, else bin index or bin file.
    st_idx = snap / "model.safetensors.index.json"
    if st_idx.is_file():
        try:
            idx = json.loads(st_idx.read_text())
            shards = sorted(set(idx.get("weight_map", {}).values()))
        except Exception:
            return None
        if not shards:
            return None
        for s in shards:
            p = snap / s
            if not p.is_file() or p.stat().st_size == 0:
                return None
        return snap

    st_files = [p for p in snap.glob("*.safetensors") if p.is_file() and p.stat().st_size > 0]
    if st_files:
        return snap

    bin_idx = snap / "pytorch_model.bin.index.json"
    if bin_idx.is_file():
        try:
            idx = json.loads(bin_idx.read_text())
            shards = sorted(set(idx.get("weight_map", {}).values()))
        except Exception:
            return None
        if not shards:
            return None
        for s in shards:
            p = snap / s
            if not p.is_file() or p.stat().st_size == 0:
                return None
        return snap

    bin_files = [p for p in snap.glob("*.bin") if p.is_file() and p.stat().st_size > 0]
    if bin_files:
        return snap

    return None


def snapshot_weight_bytes(snap: Path) -> int:
    """Sum unique weight file sizes (following symlinks) in a snapshot."""
    seen = set()
    total = 0
    for pat in ("*.safetensors", "*.bin"):
        for p in snap.glob(pat):
            if not p.is_file():
                continue
            rp = os.path.realpath(p)
            if rp in seen:
                continue
            seen.add(rp)
            total += os.path.getsize(rp)
    return total


def dir_disk_bytes(root: Path) -> int:
    """Sum actual bytes of all regular files under root (counting each inode once)."""
    if not root.exists():
        return 0
    seen_inodes = set()
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            try:
                st = os.lstat(fp)
            except OSError:
                continue
            if not os.path.isfile(fp) or os.path.islink(fp):
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen_inodes:
                continue
            seen_inodes.add(key)
            total += st.st_size
    return total


def estimate_params_from_name(model_id: str) -> Optional[float]:
    """Heuristic parameter count in billions from model name, as fallback."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*[Bb](?:\b|[-_])", model_id)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*[Mm](?:\b|[-_])", model_id)
    if m:
        return float(m.group(1)) / 1000.0
    return None


def recommend_gpus(model_id: str, snap: Optional[Path] = None, params: Optional[int] = None) -> int:
    """Choose GPU count for an 80 GB H100 node: 1 GPU up to ~20B, 2 GPUs for >20B."""
    if params is not None and params > SINGLE_GPU_MAX_PARAMS:
        return 2
    if snap is not None and snap.exists():
        # Check config torch_dtype to adjust fp32-on-disk weights (e.g. marin-32b-base is 130 GB fp32 = 65 GB bf16)
        wbytes = snapshot_weight_bytes(snap)
        dtype_str = ""
        cfg_p = snap / "config.json"
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text())
                dtype_str = str(cfg.get("torch_dtype") or cfg.get("dtype") or "").lower()
            except Exception:
                pass
        bf16_bytes = wbytes // 2 if "float32" in dtype_str else wbytes
        if bf16_bytes > SINGLE_GPU_MAX_BF16_BYTES:
            return 2
    est_b = estimate_params_from_name(model_id)
    if est_b is not None and est_b > 20.5:
        return 2
    return 1


def result_path_for(model_id: str, results_dir: Path = RESULTS_DIR) -> Path:
    return results_dir / f"{slug_for(model_id)}.json"


def result_is_complete(model_id: str, required_corpora: set[str], results_dir: Path = RESULTS_DIR) -> bool:
    """True iff results/<slug>.json exists and contains non-empty results for every required corpus."""
    rp = result_path_for(model_id, results_dir)
    if not rp.is_file():
        return False
    try:
        data = json.loads(rp.read_text())
    except Exception:
        return False
    corpora = data.get("corpora")
    if not isinstance(corpora, dict):
        return False
    for c in required_corpora:
        entry = corpora.get(c)
        if not isinstance(entry, dict) or entry.get("n_docs", 0) <= 0:
            return False
    return True


def load_skipped(skipped_file: Path = SKIPPED_FILE) -> dict[str, dict]:
    """Return {model_id: record} from skipped.jsonl."""
    out: dict[str, dict] = {}
    if not skipped_file.is_file():
        return out
    for line in skipped_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if "model" in rec:
                out[rec["model"]] = rec
        except Exception:
            continue
    return out


def record_skipped(model_id: str, stage: str, reason: str, error: str = "",
                   skipped_file: Path = SKIPPED_FILE) -> None:
    """Append a skipped-model entry safely under an fcntl file lock."""
    skipped_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = skipped_file.parent / (".lock_" + skipped_file.name)
    rec = {
        "model": model_id,
        "hf_repo_id": resolve_hf_repo(model_id),
        "slug": slug_for(model_id),
        "stage": stage,
        "reason": reason,
        "error": error[:400],
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(lock_path, "a") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            with open(skipped_file, "a", encoding="utf-8") as sf:
                sf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sf.flush()
                os.fsync(sf.fileno())
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def ready_marker_path(model_id: str, ready_dir: Path = READY_DIR) -> Path:
    return ready_dir / f"{slug_for(model_id)}.json"


def find_model_source(model_id: str,
                      shared_hub: Path = SHARED_HUB_DIR,
                      stage_hub: Path = STAGE_HUB_DIR,
                      ready_dir: Path = READY_DIR) -> tuple[Optional[str], Optional[Path]]:
    """Locate a runnable local snapshot: ('shared', snap) first, else ('staged', snap), else (None, None)."""
    hf_id = resolve_hf_repo(model_id)
    snap = find_complete_snapshot(hf_id, shared_hub)
    if snap is not None:
        return "shared", snap
    marker = ready_marker_path(model_id, ready_dir)
    if marker.is_file():
        snap = find_complete_snapshot(hf_id, stage_hub)
        if snap is not None:
            return "staged", snap
    return None, None
