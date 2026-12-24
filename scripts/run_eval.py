"""Evaluate HARI-AAG and full ablation ladder on V*Bench, HR-Bench 4K/8K, or Visual CoT test.

Supports resumable .jsonl logging and shard splitting for Kaggle T4x2 data parallelism.

Usage:
    python scripts/run_eval.py --config configs/default.yaml --benchmark vstar --method hari_aag
    python scripts/run_eval.py --config configs/default.yaml --benchmark hr4k --method all --cycles 0 1 2 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import load_hrbench, load_viscot_split, load_vstar
from src.models import FlorenceGrounderModel, QwenVLM
from src.pipeline import HARIAAGPipeline
from src.utils import (
    append_jsonl,
    bootstrap_ci,
    ensure_dir,
    load_config,
    paired_bootstrap_diff,
    read_jsonl,
    set_seed,
    shard_list,
)

ABLATION_LADDER = [
    "b1_05mp",
    "b2_1mp",
    "b2_native",
    "activescope_2b",
    "hari_v2",
    "hari_pool",
    "hari_mloc",
    "hari_rand_tie",
    "hari_aag",
]

NEEDS_GROUNDER = {"hari_v2", "hari_pool", "hari_mloc", "hari_rand_tie", "hari_aag"}


def load_benchmark_samples(args: argparse.Namespace, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    data_dir = cfg["paths"]["data_dir"]
    seed = int(cfg["seed"])
    if args.benchmark == "vstar":
        return load_vstar(data_dir, seed=seed, max_samples=args.max_samples)
    if args.benchmark == "hr4k":
        return load_hrbench(
            data_dir, res="4k", cycles=args.cycles, max_questions=args.max_samples, seed=seed
        )
    if args.benchmark == "hr8k":
        return load_hrbench(
            data_dir, res="8k", cycles=args.cycles, max_questions=args.max_samples, seed=seed
        )
    if args.benchmark == "viscot_test":
        assert args.viscot_json and args.image_root, (
            "--viscot-json and --image-root are required for benchmark=viscot_test"
        )
        return load_viscot_split(
            args.viscot_json,
            args.image_root,
            split_name="test",
            max_samples=args.max_samples,
            seed=seed,
        )
    raise ValueError(f"Unsupported benchmark: {args.benchmark}")


def summarize_predictions(
    out_dir: Path,
    benchmark: str,
    methods: List[str],
    results_dir: Path,
) -> pd.DataFrame:
    rows = []
    dfs: Dict[str, pd.DataFrame] = {}

    for m in methods:
        p = out_dir / f"{benchmark}_{m}.jsonl"
        recs = read_jsonl(p)
        if not recs:
            continue
        df = pd.DataFrame(recs).drop_duplicates(subset=["id"]).set_index("id")
        dfs[m] = df
        mean_acc, lo, hi = bootstrap_ci(df["correct"].values)
        row: Dict[str, Any] = {
            "method": m,
            "n": len(df),
            "acc": round(mean_acc, 4),
            "ci95": f"[{lo:.3f}, {hi:.3f}]",
            "vis_tokens": round(float(df["vis_tokens"].mean()), 1),
            "latency_s": round(float(df["latency"].mean()), 3),
            "peak_vram_gb": round(float(df["peak_vram"].max()), 2) if "peak_vram" in df else None,
        }
        for cat in sorted(df["category"].unique()):
            sub = df[df["category"] == cat]
            row[f"acc_{cat}"] = round(float(sub["correct"].mean()), 4)
        if "n_ties_triggered" in df:
            row["tie_rate"] = round(float((df["n_ties_triggered"] > 0).mean()), 3)
        if "bypass_tiebreak" in df:
            row["multi_inst_rate"] = round(float(df["bypass_tiebreak"].mean()), 3)
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    if len(summary_df):
        print("\n================ EVALUATION SUMMARY ================")
        print(summary_df.to_string(index=False))
        csv_path = results_dir / f"summary_{benchmark}.csv"
        summary_df.to_csv(csv_path, index=False)
        print(f"Saved summary table: {csv_path}")

    if "hari_aag" in dfs:
        aag = dfs["hari_aag"]
        print("\n--- Paired Delta vs HARI-AAG (clustered by qid) ---")
        for ref_m in ["b2_native", "activescope_2b", "hari_v2", "hari_rand_tie"]:
            if ref_m in dfs:
                ref = dfs[ref_m]
                common = aag.index.intersection(ref.index)
                if len(common) > 0:
                    d_mean, d_lo, d_hi = paired_bootstrap_diff(
                        aag.loc[common, "correct"].values,
                        ref.loc[common, "correct"].values,
                        cluster_ids=aag.loc[common, "qid"].values if "qid" in aag else None,
                    )
                    print(f"  hari_aag - {ref_m:14s}: {d_mean:+.4f}  95% CI [{d_lo:+.4f}, {d_hi:+.4f}] (n={len(common)})")
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HARI-AAG evaluation & ablation ladder.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--benchmark",
        type=str,
        default="vstar",
        choices=["vstar", "hr4k", "hr8k", "viscot_test"],
    )
    parser.add_argument(
        "--method",
        nargs="+",
        default=["hari_aag"],
        help="One or more methods from ablation ladder, or 'all'.",
    )
    parser.add_argument("--cycles", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--viscot-json", type=str, default=None)
    parser.add_argument("--image-root", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    methods = ABLATION_LADDER if "all" in args.method else list(args.method)
    samples = load_benchmark_samples(args, cfg)
    shard_samples = shard_list(samples, args.shard_id, args.num_shards)

    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "predictions")
    res_dir = ensure_dir(cfg["paths"]["results_dir"])

    vlm = QwenVLM(cfg["models"]["vlm_id"], cfg["models"]["dtype"], device=args.device)
    grounder = None
    if any(m in NEEDS_GROUNDER for m in methods):
        grounder = FlorenceGrounderModel(
            cfg["models"]["grounder_id"],
            cfg["models"]["dtype"],
            device=args.device,
            num_beams=int(cfg["grounding"]["florence_num_beams"]),
            max_new_tokens=int(cfg["grounding"]["florence_max_new_tokens"]),
        )
    pipe = HARIAAGPipeline(vlm, grounder, cfg)

    shard_suffix = f"_s{args.shard_id}of{args.num_shards}" if args.num_shards > 1 else ""

    for m in methods:
        pred_path = out_dir / f"{args.benchmark}_{m}{shard_suffix}.jsonl"
        done_ids = {r["id"] for r in read_jsonl(pred_path)}
        todo = [s for s in shard_samples if s["id"] not in done_ids]
        print(f"[{args.benchmark} | {m} | shard {args.shard_id}/{args.num_shards}] Remaining: {len(todo)}/{len(shard_samples)}")

        last_img_path, img = None, None
        for s in tqdm(todo, desc=f"{args.benchmark}:{m}"):
            if s["image"] != last_img_path:
                img = Image.open(s["image"]).convert("RGB")
                last_img_path = s["image"]
            assert img is not None

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            try:
                res = pipe.run_method(m, img, s)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                res = {
                    "pred": None,
                    "correct": 0,
                    "route": "OOM",
                    "vis_tokens": 0,
                    "latency": float("nan"),
                    "rois": [],
                }
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            else:
                peak_vram = 0.0

            res.update(
                id=s["id"],
                qid=s["qid"],
                cycle=s["cycle"],
                category=s["category"],
                gt=s["gt"],
                img_w=img.size[0],
                img_h=img.size[1],
                peak_vram=round(peak_vram, 3),
            )
            append_jsonl(pred_path, res)

    if args.num_shards == 1:
        summarize_predictions(out_dir, args.benchmark, methods, res_dir)


if __name__ == "__main__":
    main()
