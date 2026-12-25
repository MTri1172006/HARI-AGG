from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import binomtest
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_session3_replication import clustered_paired_stats, run_v3_escalation
from src.datasets import load_hrbench, load_mme_realworld_lite
from src.models import FlorenceGrounderModel, QwenVLM
from src.pipeline import HARIAAGPipeline
from src.utils import (
    append_jsonl,
    box_area_ratio,
    ensure_dir,
    load_config,
    mcnemar_exact,
    paired_bootstrap_diff,
    read_jsonl,
    set_seed,
    union_box,
)


def run_synthetic_smoke(vlm_id: str, cfg: Dict[str, Any], device: str = "cuda:0") -> Dict[str, Any]:
    vlm = QwenVLM(vlm_id, cfg["models"]["dtype"], device=device)
    grounder = FlorenceGrounderModel(
        cfg["models"]["grounder_id"],
        cfg["models"]["dtype"],
        device=device,
        num_beams=int(cfg["grounding"]["florence_num_beams"]),
        max_new_tokens=int(cfg["grounding"]["florence_max_new_tokens"]),
    )
    pipe = HARIAAGPipeline(vlm, grounder, cfg)
    img_8k = Image.new("RGB", (7680, 4320), color=(110, 130, 150))
    sample_5opt = {
        "id": "synthetic_8k_smoke",
        "task_type": "mcq",
        "question": "What color is the central square in the image?",
        "options": ["Red", "Blue", "Green", "Yellow", "Gray"],
        "gt": "E",
    }
    nat = pipe.run_global(img_8k, sample_5opt, pipe.p_native)
    sr = pipe.search_hari_v2_rois(img_8k, sample_5opt["question"])
    v3_rois, _, v3_ok = run_v3_escalation(pipe, img_8k, sr["phrases"] or ["square"], cfg)
    peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if torch.cuda.is_available() else 0.0
    out = {
        "vlm_id": vlm_id,
        "synthetic_shape": [7680, 4320],
        "n_options": 5,
        "native_pred": nat["pred"],
        "native_tok": nat["vis_tokens"],
        "v2_trust": sr["trust"],
        "v3_ok": v3_ok,
        "peak_vram_gb": peak_gb,
    }
    print("SYNTHETIC_SMOKE_OK:", json.dumps(out))
    return out


def image_clustered_stats(df: pd.DataFrame, col_before: str, col_after: str, cluster_col: str) -> Dict[str, Any]:
    mean_d, ci_lo, ci_hi = paired_bootstrap_diff(
        df[col_after].values, df[col_before].values, cluster_ids=df[cluster_col].values, n_boot=5000, seed=0
    )
    g = df.groupby(cluster_col)[[col_before, col_after]].mean()
    diff = g[col_after] - g[col_before]
    n_b = int((diff > 1e-9).sum())
    n_w = int((diff < -1e-9).sum())
    n_t = int(len(g) - n_b - n_w)
    n_disc = n_b + n_w
    sign_p = float(binomtest(min(n_b, n_w), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "n_items": int(len(df)),
        "n_clusters": int(len(g)),
        "acc_before": round(float(df[col_before].mean()), 4),
        "acc_after": round(float(df[col_after].mean()), 4),
        "unweighted_diff": round(float(df[col_after].mean() - df[col_before].mean()), 4),
        "cluster_mean_diff": round(float(mean_d), 4),
        "cluster_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "cluster_better_worse_tie": [n_b, n_w, n_t],
        "cluster_sign_p": round(sign_p, 6),
        "descriptive_mcnemar": mcnemar_exact(df[col_before], df[col_after]),
    }


def worker_mme(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    prereg_path: str,
    shard_id: int,
    num_shards: int,
) -> None:
    items = load_mme_realworld_lite(cfg["paths"]["data_dir"], prereg_ids_path=prereg_path)
    img_ids = sorted({it["image_id"] for it in items})
    my_imgs = {iid for idx, iid in enumerate(img_ids) if idx % num_shards == shard_id}
    shard = [it for it in items if it["image_id"] in my_imgs]

    log_path = out_dir / f"mme_500_s{shard_id}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [it for it in shard if it["id"] not in done_ids]

    last_path, img = None, None
    for s in tqdm(todo, desc=f"MME500[gpu{shard_id}]"):
        if s["image"] != last_path:
            img = Image.open(s["image"]).convert("RGB")
            last_path = s["image"]
        assert img is not None
        w, h = img.size

        t_nat0 = time.perf_counter()
        nat = pipe.run_global(img, s, pipe.p_native)
        lat_nat = time.perf_counter() - t_nat0
        torch.cuda.empty_cache()

        t_v20 = time.perf_counter()
        sr = pipe.search_hari_v2_rois(img, s["question"])
        if sr["trust"]:
            p_u, _ = pipe._build_visual_parts(img, sr["rois"], sr["phrases"], override_mode="union")
            res_v2 = pipe._answer(p_u, s)
            v2_corr, tok_v2 = int(res_v2["correct"]), int(res_v2["vis_tokens"])
            lat_v2 = time.perf_counter() - t_v20
            v3_corr, tok_v3, lat_v3 = v2_corr, tok_v2, lat_v2
            v3_esc, v3_rec = 0, 0
        else:
            v2_corr, tok_v2 = int(nat["correct"]), int(nat["vis_tokens"])
            lat_v2 = (time.perf_counter() - t_v20) + lat_nat
            v3_esc = 1
            t_esc0 = time.perf_counter()
            er, _, eok = run_v3_escalation(pipe, img, sr["phrases"], cfg)
            if eok:
                v3_rec = 1
                p_v3, _ = pipe._build_visual_parts(img, er, sr["phrases"], override_mode="union")
                res_v3 = pipe._answer(p_v3, s)
                v3_corr, tok_v3 = int(res_v3["correct"]), int(res_v3["vis_tokens"])
                lat_v3 = (time.perf_counter() - t_v20)
            else:
                v3_rec = 0
                v3_corr, tok_v3 = v2_corr, tok_v2
                lat_v3 = lat_v2 + (time.perf_counter() - t_esc0)

        peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if torch.cuda.is_available() else 0.0
        torch.cuda.empty_cache()

        append_jsonl(
            log_path,
            {
                "id": s["id"],
                "idx": int(s["idx"]),
                "qid": s["qid"],
                "image_id": s["image_id"],
                "subtask": s["subtask"],
                "category": s["category"],
                "img_w": w,
                "img_h": h,
                "v2_trust": int(sr["trust"]),
                "v3_esc": v3_esc,
                "v3_rec": v3_rec,
                "native_correct": int(nat["correct"]),
                "v2_union_correct": v2_corr,
                "v3_union_correct": v3_corr,
                "tok_native": int(nat["vis_tokens"]),
                "tok_v2_union": tok_v2,
                "tok_v3_union": tok_v3,
                "lat_native": round(lat_nat, 3),
                "lat_v2": round(lat_v2, 3),
                "lat_v3": round(lat_v3, 3),
                "peak_vram_gb": peak_gb,
            },
        )


def aggregate_mme(out_dir: Path, num_shards: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        rows.extend(read_jsonl(out_dir / f"mme_500_s{sid}.jsonl"))
    df = pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)
    tok_nat = float(df["tok_native"].mean())
    tok_v2 = float(df["tok_v2_union"].mean())
    tok_v3 = float(df["tok_v3_union"].mean())

    by_subtask: Dict[str, Any] = {}
    for st in sorted(df["subtask"].unique()):
        sub = df[df["subtask"] == st]
        by_subtask[st] = {
            "n_items": int(len(sub)),
            "n_images": int(sub["image_id"].nunique()),
            "trust_v2": round(float(sub["v2_trust"].mean()), 4),
            "trust_v3": round(float(((sub["v2_trust"] == 1) | (sub["v3_rec"] == 1)).mean()), 4),
            "acc_native": round(float(sub["native_correct"].mean()), 4),
            "acc_v2_union": round(float(sub["v2_union_correct"].mean()), 4),
            "acc_v3_union": round(float(sub["v3_union_correct"].mean()), 4),
            "v3_vs_native": image_clustered_stats(sub, "native_correct", "v3_union_correct", "image_id"),
        }

    return {
        "n_items": int(len(df)),
        "n_unique_images": int(df["image_id"].nunique()),
        "mean_img_mp": round(float((df["img_w"] * df["img_h"]).mean() / 1e6), 3),
        "peak_vram_gb_max": float(df["peak_vram_gb"].max()) if len(df) else 0.0,
        "trust_rate_v2": round(float(df["v2_trust"].mean()), 4),
        "trust_rate_v3": round(float(((df["v2_trust"] == 1) | (df["v3_rec"] == 1)).mean()), 4),
        "n_v3_recovered": int(df["v3_rec"].sum()),
        "acc_native": round(float(df["native_correct"].mean()), 4),
        "acc_v2_union": round(float(df["v2_union_correct"].mean()), 4),
        "acc_v3_union": round(float(df["v3_union_correct"].mean()), 4),
        "mean_tokens": {
            "native": round(tok_nat, 1),
            "v2_union": round(tok_v2, 1),
            "v3_union": round(tok_v3, 1),
            "v3_to_native_ratio": round(tok_v3 / max(1.0, tok_nat), 4),
        },
        "mean_latency_s": {
            "native": round(float(df["lat_native"].mean()), 2),
            "v2_union": round(float(df["lat_v2"].mean()), 2),
            "v3_union": round(float(df["lat_v3"].mean()), 2),
        },
        "v3_union_vs_native": image_clustered_stats(df, "native_correct", "v3_union_correct", "image_id"),
        "v2_union_vs_native": image_clustered_stats(df, "native_correct", "v2_union_correct", "image_id"),
        "v3_vs_v2_union": image_clustered_stats(df, "v2_union_correct", "v3_union_correct", "image_id"),
        "by_subtask": by_subtask,
        "per_item_compact": [
            [int(r.idx), str(r.image_id), str(r.subtask), int(r.native_correct), int(r.v2_union_correct), int(r.v3_union_correct)]
            for r in df.itertuples()
        ],
    }


def worker_hr8k(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    cycles: Sequence[int],
    shard_id: int,
    num_shards: int,
) -> None:
    items = load_hrbench(cfg["paths"]["data_dir"], res="8k", cycles=list(cycles), seed=int(cfg["seed"]))
    qids = sorted({int(it["qid"]) for it in items})
    my_qids = {q for idx, q in enumerate(qids) if idx % num_shards == shard_id}
    shard = [it for it in items if int(it["qid"]) in my_qids]

    log_path = out_dir / f"hr_8k_s{shard_id}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [it for it in shard if it["id"] not in done_ids]

    roi_cache: Dict[int, Dict[str, Any]] = {}
    last_path, img = None, None

    for s in tqdm(todo, desc=f"HR-8k[gpu{shard_id}]"):
        if s["image"] != last_path:
            img = Image.open(s["image"]).convert("RGB")
            last_path = s["image"]
        assert img is not None
        w, h = img.size
        qid = int(s["qid"])

        if qid not in roi_cache:
            sr = pipe.search_hari_v2_rois(img, s["question"])
            rois = sr["rois"]
            trust = bool(sr["trust"])
            u_area = (
                box_area_ratio(
                    union_box(rois, w, h, float(cfg["grounding"]["expand_margin"]), float(cfg["grounding"]["min_pad_px"])),
                    w,
                    h,
                )
                if rois
                else float("nan")
            )
            v3_rois, v3_trust, v3_esc = rois, trust, 0
            if not trust:
                v3_esc = 1
                er, _, eok = run_v3_escalation(pipe, img, sr["phrases"], cfg)
                if eok:
                    v3_rois, v3_trust = er, True
            roi_cache[qid] = {
                "rois": rois,
                "phrases": sr["phrases"],
                "trust": trust,
                "union_area": u_area,
                "v3_rois": v3_rois,
                "v3_trust": v3_trust,
                "v3_esc": v3_esc,
            }

        rc = roi_cache[qid]
        nat = pipe.run_global(img, s, pipe.p_native)
        torch.cuda.empty_cache()

        if rc["trust"]:
            p_u, _ = pipe._build_visual_parts(img, rc["rois"], rc["phrases"], override_mode="union")
            res_u = pipe._answer(p_u, s)
            p_c, _ = pipe._build_visual_parts(img, rc["rois"], rc["phrases"], override_mode="crops_text_coords")
            res_c = pipe._answer(p_c, s)
            v2_u_corr, tok_v2_u = int(res_u["correct"]), int(res_u["vis_tokens"])
            v2_c_corr, tok_v2_c = int(res_c["correct"]), int(res_c["vis_tokens"])
            v3_u_corr, tok_v3_u = v2_u_corr, tok_v2_u
        else:
            v2_u_corr, tok_v2_u = int(nat["correct"]), int(nat["vis_tokens"])
            v2_c_corr, tok_v2_c = int(nat["correct"]), int(nat["vis_tokens"])
            if rc["v3_trust"]:
                p_v3, _ = pipe._build_visual_parts(img, rc["v3_rois"], rc["phrases"], override_mode="union")
                res_v3 = pipe._answer(p_v3, s)
                v3_u_corr, tok_v3_u = int(res_v3["correct"]), int(res_v3["vis_tokens"])
            else:
                v3_u_corr, tok_v3_u = int(nat["correct"]), int(nat["vis_tokens"])

        peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if torch.cuda.is_available() else 0.0
        torch.cuda.empty_cache()

        append_jsonl(
            log_path,
            {
                "id": s["id"],
                "qid": qid,
                "cycle": int(s["cycle"]),
                "category": s["category"],
                "trust": int(rc["trust"]),
                "v3_trust": int(rc["v3_trust"]),
                "v3_esc": int(rc["v3_esc"]),
                "union_area": rc["union_area"],
                "native_correct": int(nat["correct"]),
                "v2_union_correct": v2_u_corr,
                "v2_coords_correct": v2_c_corr,
                "v3_union_correct": v3_u_corr,
                "tok_native": int(nat["vis_tokens"]),
                "tok_v2_union": tok_v2_u,
                "tok_v2_coords": tok_v2_c,
                "tok_v3_union": tok_v3_u,
                "peak_vram_gb": peak_gb,
            },
        )


def aggregate_hr8k(out_dir: Path, num_shards: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        rows.extend(read_jsonl(out_dir / f"hr_8k_s{sid}.jsonl"))
    df = pd.DataFrame(rows)
    report: Dict[str, Any] = {
        "res": "8k",
        "n_rows": int(len(df)),
        "n_qids": int(df["qid"].nunique()),
        "peak_vram_gb_max": float(df["peak_vram_gb"].max()) if len(df) else 0.0,
        "splits": {},
    }
    for split_name, sub in [("overall", df), ("single", df[df["category"] == "single"]), ("cross", df[df["category"] == "cross"])]:
        if len(sub) == 0:
            continue
        q_u = sub.drop_duplicates("qid")
        tok_n = float(sub["tok_native"].mean())
        tok_v3 = float(sub["tok_v3_union"].mean())
        report["splits"][split_name] = {
            "n_qids": int(len(q_u)),
            "n_rows": int(len(sub)),
            "trust_rate_v2": round(float(q_u["trust"].mean()), 4),
            "trust_rate_v3": round(float(q_u["v3_trust"].mean()), 4),
            "n_v3_recovered_qids": int(((q_u["trust"] == 0) & (q_u["v3_trust"] == 1)).sum()),
            "acc_native": round(float(sub["native_correct"].mean()), 4),
            "acc_v2_union": round(float(sub["v2_union_correct"].mean()), 4),
            "acc_v2_coords": round(float(sub["v2_coords_correct"].mean()), 4),
            "acc_v3_union": round(float(sub["v3_union_correct"].mean()), 4),
            "mean_tokens": {
                "native": round(tok_n, 1),
                "v2_union": round(float(sub["tok_v2_union"].mean()), 1),
                "v2_coords": round(float(sub["tok_v2_coords"].mean()), 1),
                "v3_union": round(tok_v3, 1),
                "v3_to_native_ratio": round(tok_v3 / max(1.0, tok_n), 4),
            },
            "clustered_v2_union_vs_native": clustered_paired_stats(sub, "native_correct", "v2_union_correct"),
            "clustered_v2_coords_vs_native": clustered_paired_stats(sub, "native_correct", "v2_coords_correct"),
            "clustered_v3_union_vs_native": clustered_paired_stats(sub, "native_correct", "v3_union_correct"),
            "clustered_v3_vs_v2_union": clustered_paired_stats(sub, "v2_union_correct", "v3_union_correct"),
            "clustered_v2_coords_vs_v2_union": clustered_paired_stats(sub, "v2_union_correct", "v2_coords_correct"),
        }

    g_q = df.groupby(["qid", "category"])[["native_correct", "v2_union_correct", "v2_coords_correct", "v3_union_correct"]].mean().reset_index()
    report["per_qid_compact"] = [
        [int(r.qid), str(r.category), round(float(r.native_correct), 4), round(float(r.v2_union_correct), 4), round(float(r.v2_coords_correct), 4), round(float(r.v3_union_correct), 4)]
        for r in g_q.itertuples()
    ]
    return report


def run_workers(args: argparse.Namespace, num_workers: int) -> None:
    procs = []
    for wid in range(num_workers):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            args.config,
            "--vlm-id",
            args.vlm_id,
            "--tag",
            args.tag,
            "--task",
            args.task,
            "--prereg-ids",
            args.prereg_ids,
            "--worker",
            "--shard-id",
            str(wid),
            "--num-shards",
            str(num_workers),
            "--device",
            f"cuda:{wid}",
        ]
        if args.cycles:
            cmd += ["--cycles"] + [str(c) for c in args.cycles]
        procs.append(subprocess.Popen(cmd))
        # Stagger worker start to avoid HF sigstore TUF symlink race on fresh VMs
        if wid + 1 < num_workers:
            time.sleep(3)
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise SystemExit(f"Worker(s) failed with exit codes {codes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Session 5 Frozen Evaluation: Synthetic Smoke, MME-RealWorld-Lite 500, HR-Bench 8K.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--vlm-id", type=str, default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--tag", type=str, default="qwen3_2b")
    parser.add_argument("--task", type=str, required=True, choices=["synthetic_smoke", "mme", "hr8k"])
    parser.add_argument("--prereg-ids", type=str, default="prereg_mme_500_ids.json")
    parser.add_argument("--cycles", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    if args.task == "synthetic_smoke":
        run_synthetic_smoke(args.vlm_id, cfg, device=args.device)
        return

    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "session5" / args.tag)
    res_dir = ensure_dir(cfg["paths"]["results_dir"])

    if args.worker:
        vlm = QwenVLM(args.vlm_id, cfg["models"]["dtype"], device=args.device)
        grounder = FlorenceGrounderModel(
            cfg["models"]["grounder_id"],
            cfg["models"]["dtype"],
            device=args.device,
            num_beams=int(cfg["grounding"]["florence_num_beams"]),
            max_new_tokens=int(cfg["grounding"]["florence_max_new_tokens"]),
        )
        pipe = HARIAAGPipeline(vlm, grounder, cfg)
        if args.task == "mme":
            worker_mme(pipe, cfg, out_dir, args.prereg_ids, args.shard_id, args.num_shards)
        else:
            worker_hr8k(pipe, cfg, out_dir, args.cycles, args.shard_id, args.num_shards)
        return

    n_workers = args.num_gpus if args.num_gpus is not None else max(1, torch.cuda.device_count())
    from huggingface_hub import snapshot_download

    print(f"[Session5/{args.tag}/{args.task}] Pre-caching models & dataset...")
    snapshot_download(args.vlm_id)
    snapshot_download(cfg["models"]["grounder_id"])
    if args.task == "mme":
        load_mme_realworld_lite(cfg["paths"]["data_dir"], prereg_ids_path=args.prereg_ids)
    else:
        load_hrbench(cfg["paths"]["data_dir"], res="8k", cycles=args.cycles, seed=int(cfg["seed"]))

    t0 = time.perf_counter()
    run_workers(args, n_workers)
    elapsed = round(time.perf_counter() - t0, 1)

    if args.task == "mme":
        summary = aggregate_mme(out_dir, n_workers)
        out_name = f"session5_{args.tag}_mme500_summary.json"
    else:
        summary = aggregate_hr8k(out_dir, n_workers)
        out_name = f"session5_{args.tag}_hr8k_summary.json"

    summary["vlm_id"] = args.vlm_id
    summary["tag"] = args.tag
    summary["elapsed_s"] = elapsed

    out_json = res_dir / out_name
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Print compact headline summary without dumping 500-row per_item array to stdout
    printable = {k: v for k, v in summary.items() if k not in ("per_item_compact", "per_qid_compact")}
    print(f"\n================ SESSION 5 [{args.tag}/{args.task}] SUMMARY ================")
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    print(f"SAVED_TO: {out_json}")


if __name__ == "__main__":
    main()
