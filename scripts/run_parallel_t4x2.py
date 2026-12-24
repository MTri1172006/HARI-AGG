"""Kaggle T4x2 Data-Parallel Launcher: runs 2 independent GPU workers concurrently (~2x speedup).

Usage:
    python scripts/run_parallel_t4x2.py --config configs/default.yaml --benchmark hr4k --method hari_aag b2_native hari_v2
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_eval import ABLATION_LADDER, summarize_predictions
from src.utils import append_jsonl, ensure_dir, load_config, read_jsonl


def merge_shards(out_dir: Path, benchmark: str, methods: List[str], num_shards: int) -> None:
    for m in methods:
        merged_path = out_dir / f"{benchmark}_{m}.jsonl"
        seen = {r["id"] for r in read_jsonl(merged_path)}
        added = 0
        for sid in range(num_shards):
            sp = out_dir / f"{benchmark}_{m}_s{sid}of{num_shards}.jsonl"
            for r in read_jsonl(sp):
                if r["id"] not in seen:
                    append_jsonl(merged_path, r)
                    seen.add(r["id"])
                    added += 1
        print(f"[Merge] {merged_path.name}: +{added} rows (total {len(seen)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch 2-GPU data-parallel eval on Kaggle T4x2.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--benchmark", type=str, default="vstar", choices=["vstar", "hr4k", "hr8k", "viscot_test"])
    parser.add_argument("--method", nargs="+", default=["hari_aag"])
    parser.add_argument("--cycles", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-gpus", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    methods = ABLATION_LADDER if "all" in args.method else list(args.method)

    # Pre-download datasets once on main process so parallel workers don't race on HF Hub cache
    from src.datasets import download_hrbench, download_vstar

    if args.benchmark == "vstar":
        download_vstar(cfg["paths"]["data_dir"])
    elif args.benchmark in ("hr4k", "hr8k"):
        download_hrbench(cfg["paths"]["data_dir"])

    procs = []
    for gpu_id in range(args.num_gpus):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_eval.py"),
            "--config", args.config,
            "--benchmark", args.benchmark,
            "--method", *methods,
            "--cycles", *[str(c) for c in args.cycles],
            "--device", "cuda:0",
            "--shard-id", str(gpu_id),
            "--num-shards", str(args.num_gpus),
        ]
        if args.max_samples is not None:
            cmd += ["--max-samples", str(args.max_samples)]
        print(f"[GPU {gpu_id}] Launching: {' '.join(cmd)}")
        procs.append(subprocess.Popen(cmd, env=env))

    exit_codes = [p.wait() for p in procs]
    if any(code != 0 for code in exit_codes):
        raise SystemExit(f"Worker failed with exit codes: {exit_codes}")

    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "predictions")
    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    merge_shards(out_dir, args.benchmark, methods, args.num_gpus)
    summarize_predictions(out_dir, args.benchmark, methods, res_dir)


if __name__ == "__main__":
    main()
