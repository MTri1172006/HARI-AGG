from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy.stats import binomtest
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import load_hrbench, load_vstar
from src.grounder import ground_full_pool
from src.models import FlorenceGrounderModel, QwenVLM
from src.pipeline import HARIAAGPipeline
from src.prompts import question_conditioned_verify_prompt, unary_verify_prompt
from src.utils import (
    append_jsonl,
    box_area_ratio,
    box_cover_gt,
    crop_safe,
    ensure_dir,
    expand_box,
    fit_budget,
    iou,
    load_config,
    mcnemar_exact,
    paired_bootstrap_diff,
    read_jsonl,
    set_seed,
    union_box,
    xywh_to_xyxy,
)


def box_hits_any_gt(box_xyxy: Sequence[float], gt_bboxes_xywh: Sequence[Sequence[float]], thresh: float = 0.5) -> int:
    if not gt_bboxes_xywh:
        return 0
    return int(any(box_cover_gt(box_xyxy, xywh_to_xyxy(g)) >= thresh for g in gt_bboxes_xywh))


def draw_box_on_image(img: Image.Image, box_xyxy: Sequence[float]) -> Image.Image:
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    w, h = vis.size
    lw = max(3, int(round(min(w, h) * 0.005)))
    draw.rectangle([float(x) for x in box_xyxy], outline=(255, 0, 0), width=lw)
    return vis


def pad_box_scale(box_xyxy: Sequence[float], w: int, h: int, scale: float = 2.0) -> List[float]:
    x1, y1, x2, y2 = map(float, box_xyxy)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = max(1.0, (x2 - x1) * scale), max(1.0, (y2 - y1) * scale)
    return [
        max(0.0, cx - 0.5 * bw),
        max(0.0, cy - 0.5 * bh),
        min(float(w), cx + 0.5 * bw),
        min(float(h), cy + 0.5 * bh),
    ]


def clustered_paired_stats(df: pd.DataFrame, col_before: str, col_after: str) -> Dict[str, Any]:
    g = df.groupby("qid")[[col_before, col_after]].mean()
    diff = g[col_after] - g[col_before]
    n_better = int((diff > 1e-9).sum())
    n_worse = int((diff < -1e-9).sum())
    n_tie = int(len(g) - n_better - n_worse)
    n_disc = n_better + n_worse
    sign_p = float(binomtest(min(n_better, n_worse), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    mean_d, ci_lo, ci_hi = paired_bootstrap_diff(
        df[col_after].values, df[col_before].values, cluster_ids=df["qid"].values, n_boot=5000, seed=0
    )
    return {
        "n_qids": int(len(g)),
        "n_rows": int(len(df)),
        "acc_before": round(float(df[col_before].mean()), 4),
        "acc_after": round(float(df[col_after].mean()), 4),
        "diff": round(float(mean_d), 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "qid_better": n_better,
        "qid_worse": n_worse,
        "qid_tie": n_tie,
        "qid_sign_p": round(sign_p, 6),
    }


def worker_vstar_oracle(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    shard_id: int,
    num_shards: int,
    max_samples: int | None = None,
) -> None:
    samples = load_vstar(cfg["paths"]["data_dir"], seed=int(cfg["seed"]), max_samples=max_samples)
    shard = [s for idx, s in enumerate(samples) if idx % num_shards == shard_id]
    log_path = out_dir / f"vstar_oracle_s{shard_id}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [s for s in shard if s["id"] not in done_ids]
    gcfg = cfg["grounding"]

    for s in tqdm(todo, desc=f"V*Oracle[gpu{shard_id}]"):
        img = Image.open(s["image"]).convert("RGB")
        w, h = img.size
        v2 = pipe.run_hari_v2(img, s)
        rec: Dict[str, Any] = {
            "id": s["id"],
            "category": s["category"],
            "v2_route": v2["route"],
            "v2_correct": int(v2["correct"]),
            "v2_gt_hit": 0 if pd.isna(v2.get("gt_hit")) else int(v2["gt_hit"]),
            "v2_min_p": v2.get("min_p"),
            "phrases": v2["phrases"],
            "oracle_correct": int(v2["correct"]),
            "oracle_tok": int(v2["vis_tokens"]),
        }
        if v2["route"] == "fallback_native" and s.get("bbox"):
            gt_rois = [
                expand_box(
                    xywh_to_xyxy(g),
                    w,
                    h,
                    margin=float(gcfg["expand_margin"]),
                    min_pad=float(gcfg["min_pad_px"]),
                )
                for g in s["bbox"]
            ]
            parts, _ = pipe._build_visual_parts(img, gt_rois, v2["phrases"], override_mode="union")
            ora = pipe._answer(parts, s)
            rec["oracle_correct"] = int(ora["correct"])
            rec["oracle_tok"] = int(ora["vis_tokens"])
        append_jsonl(log_path, rec)


def aggregate_vstar_oracle(out_dir: Path, num_shards: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        rows.extend(read_jsonl(out_dir / f"vstar_oracle_s{sid}.jsonl"))
    df = pd.DataFrame(rows)
    fb = df[df["v2_route"] == "fallback_native"]
    mc = mcnemar_exact(fb["v2_correct"], fb["oracle_correct"]) if len(fb) else {}
    by_cat = {}
    for cat in sorted(fb["category"].unique()):
        sub = fb[fb["category"] == cat]
        by_cat[cat] = mcnemar_exact(sub["v2_correct"], sub["oracle_correct"])
    by_hit = {}
    for hv in [0, 1]:
        sub = fb[fb["v2_gt_hit"] == hv]
        if len(sub):
            by_hit[f"v2_gt_hit_{hv}"] = mcnemar_exact(sub["v2_correct"], sub["oracle_correct"])
    net = int(mc.get("net_gain", 0))
    return {
        "n_total": int(len(df)),
        "v2_acc_all": round(float(df["v2_correct"].mean()), 4),
        "oracle_on_fallback_acc_all": round(float(df["oracle_correct"].mean()), 4),
        "n_fallback": int(len(fb)),
        "fallback_oracle_vs_native": mc,
        "fallback_by_category": by_cat,
        "fallback_by_v2_gt_hit": by_hit,
        "ORACLE_PASS_GE_5": bool(net >= 5),
    }


def worker_vstar_probe(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    shard_id: int,
    num_shards: int,
    max_samples: int | None = None,
) -> None:
    oracle_rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        oracle_rows.extend(read_jsonl(out_dir / f"vstar_oracle_s{sid}.jsonl"))
    fb_map = {r["id"]: r for r in oracle_rows if r["v2_route"] == "fallback_native"}

    samples = load_vstar(cfg["paths"]["data_dir"], seed=int(cfg["seed"]), max_samples=max_samples)
    fb_samples = [s for s in samples if s["id"] in fb_map]
    shard = [s for idx, s in enumerate(fb_samples) if idx % num_shards == shard_id]

    log_path = out_dir / f"vstar_probe_s{shard_id}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [s for s in shard if s["id"] not in done_ids]
    gcfg = cfg["grounding"]
    tau = float(cfg["verification"]["tau_margin"])

    variants = [
        ("tight", "unary"),
        ("tight", "mloc"),
        ("padded2x", "unary"),
        ("padded2x", "mloc"),
        ("dual_view", "unary"),
        ("dual_view", "mloc"),
    ]

    for s in tqdm(todo, desc=f"V*Probe3x2[gpu{shard_id}]"):
        img = Image.open(s["image"]).convert("RGB")
        w, h = img.size
        base = fb_map[s["id"]]
        phrases = base["phrases"]
        gt_bboxes = s.get("bbox") or []

        pools: List[Tuple[str, List[Dict[str, Any]]]] = []
        for ph in phrases:
            pool, _ = ground_full_pool(
                pipe.grounder,
                img,
                ph,
                k=int(gcfg["tile_grid"]),
                overlap=float(gcfg["tile_overlap"]),
                expand_margin=float(gcfg["expand_margin"]),
                min_pad_px=float(gcfg["min_pad_px"]),
                max_area_ratio=float(gcfg["max_box_area_ratio"]),
                nms_iou_thresh=float(gcfg["nms_iou_thresh"]),
                max_pool=int(gcfg["max_pool_per_phrase"]),
                batch_tiles=bool(gcfg["batch_tiles"]),
                keep_only_first_per_tile=False,
            )
            pools.append((ph, pool))

        variant_out: Dict[str, Any] = {}
        for view_mode, prompt_mode in variants:
            key = f"{view_mode}_{prompt_mode}"
            chosen_rois: List[List[float]] = []
            any_fail = False
            gt_margins, wrong_margins = [], []

            for ph, pool in pools:
                p_txt = (
                    unary_verify_prompt(ph)
                    if prompt_mode == "unary"
                    else question_conditioned_verify_prompt(s["question"], ph)
                )
                scored = []
                for c in pool:
                    b = c["box"]
                    if view_mode == "tight":
                        crop = fit_budget(crop_safe(img, b), pipe.p_verify, pipe.min_verify)
                        m, _ = pipe.vlm.yes_no_margin_single(crop, p_txt)
                    elif view_mode == "padded2x":
                        pb = pad_box_scale(b, w, h, scale=2.0)
                        crop = fit_budget(crop_safe(img, pb), pipe.p_verify, pipe.min_verify)
                        m, _ = pipe.vlm.yes_no_margin_single(crop, p_txt)
                    else:
                        marked = fit_budget(draw_box_on_image(img, b), pipe.p_low)
                        crop = fit_budget(crop_safe(img, b), pipe.p_verify, pipe.min_verify)
                        m, _ = pipe.vlm.yes_no_margin_parts(
                            [
                                ("text", "Full image (red box marks candidate region):"),
                                ("img", marked),
                                ("text", "Zoomed candidate region:"),
                                ("img", crop),
                                ("text", p_txt),
                            ]
                        )
                    is_hit = box_hits_any_gt(b, gt_bboxes)
                    if is_hit:
                        gt_margins.append(m)
                    else:
                        wrong_margins.append(m)
                    scored.append((m, b, is_hit))

                if not scored:
                    any_fail = True
                    continue
                scored.sort(key=lambda x: x[0], reverse=True)
                if scored[0][0] < tau:
                    any_fail = True
                    continue
                if all(iou(scored[0][1], r) < float(gcfg["nms_iou_thresh"]) for r in chosen_rois):
                    chosen_rois.append(scored[0][1])

            if chosen_rois and not any_fail:
                parts, _ = pipe._build_visual_parts(img, chosen_rois, phrases, override_mode="union")
                ans = pipe._answer(parts, s)
                corr = int(ans["correct"])
                routed = 1
                hit_all = int(
                    bool(gt_bboxes)
                    and all(any(box_cover_gt(r, xywh_to_xyxy(g)) >= 0.5 for r in chosen_rois) for g in gt_bboxes)
                )
            else:
                corr = int(base["v2_correct"])
                routed = 0
                hit_all = 0

            variant_out[key] = {
                "routed_roi": routed,
                "correct": corr,
                "gt_hit": hit_all,
                "mean_gt_m": float(np.mean(gt_margins)) if gt_margins else None,
                "mean_wrong_m": float(np.mean(wrong_margins)) if wrong_margins else None,
            }

        append_jsonl(
            log_path,
            {
                "id": s["id"],
                "category": s["category"],
                "native_correct": int(base["v2_correct"]),
                "oracle_correct": int(base["oracle_correct"]),
                "variants": variant_out,
            },
        )


def aggregate_vstar_probe(out_dir: Path, num_shards: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        rows.extend(read_jsonl(out_dir / f"vstar_probe_s{sid}.jsonl"))
    if not rows:
        return {}
    native = [r["native_correct"] for r in rows]
    summary: Dict[str, Any] = {"n_fallback": len(rows), "variants": {}}
    keys = list(rows[0]["variants"].keys())
    for k in keys:
        preds = [r["variants"][k]["correct"] for r in rows]
        routed = [r["variants"][k]["routed_roi"] for r in rows]
        hits = [r["variants"][k]["gt_hit"] for r in rows if r["variants"][k]["routed_roi"] == 1]
        gt_ms = [r["variants"][k]["mean_gt_m"] for r in rows if r["variants"][k]["mean_gt_m"] is not None]
        wr_ms = [r["variants"][k]["mean_wrong_m"] for r in rows if r["variants"][k]["mean_wrong_m"] is not None]
        mc = mcnemar_exact(native, preds)
        summary["variants"][k] = {
            "n_routed_to_roi": int(sum(routed)),
            "routed_gt_hit_rate": round(float(np.mean(hits)), 4) if hits else None,
            "mean_gt_margin": round(float(np.mean(gt_ms)), 3) if gt_ms else None,
            "mean_wrong_margin": round(float(np.mean(wr_ms)), 3) if wr_ms else None,
            **mc,
        }
    return summary


def worker_hr4k(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    cycles: Sequence[int],
    shard_id: int,
    num_shards: int,
    max_questions: int | None = None,
) -> None:
    items = load_hrbench(
        cfg["paths"]["data_dir"],
        res="4k",
        cycles=list(cycles),
        max_questions=max_questions,
        seed=int(cfg["seed"]),
    )
    qids = sorted({int(it["qid"]) for it in items})
    my_qids = {q for idx, q in enumerate(qids) if idx % num_shards == shard_id}
    shard_items = [it for it in items if int(it["qid"]) in my_qids]

    log_path = out_dir / f"hr4k_4cycle_s{shard_id}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [it for it in shard_items if it["id"] not in done_ids]

    roi_cache: Dict[int, Dict[str, Any]] = {}
    last_path, img = None, None
    trust_th = float(cfg["verification"]["hari_v2_trust_th"])

    for s in tqdm(todo, desc=f"HR4K-4cyc[gpu{shard_id}]"):
        if s["image"] != last_path:
            img = Image.open(s["image"]).convert("RGB")
            last_path = s["image"]
        assert img is not None
        w, h = img.size
        qid = int(s["qid"])

        if qid not in roi_cache:
            v2_probe = pipe.run_hari_v2(img, s)
            rois = v2_probe["rois"]
            if rois:
                ub = union_box(
                    rois,
                    w,
                    h,
                    margin=float(cfg["grounding"]["expand_margin"]),
                    min_pad=float(cfg["grounding"]["min_pad_px"]),
                )
                u_area = box_area_ratio(ub, w, h)
                sum_area = sum(box_area_ratio(b, w, h) for b in rois)
                fill_ratio = float(min(1.0, sum_area / max(1e-6, u_area)))
            else:
                u_area = float("nan")
                fill_ratio = float("nan")
            min_p = v2_probe["min_p"]
            trust = bool(rois) and (min_p is not None) and (float(min_p) >= trust_th)
            roi_cache[qid] = {
                "rois": rois,
                "phrases": v2_probe["phrases"],
                "min_p": min_p,
                "trust": trust,
                "union_area": u_area,
                "fill_ratio": fill_ratio,
                "t_roi": v2_probe["t_roi"],
                "n_flo": v2_probe["n_flo"],
                "n_stop": v2_probe["n_stop"],
            }

        rc = roi_cache[qid]
        nat = pipe.run_global(img, s, pipe.p_native)

        p_union, _ = pipe._build_visual_parts(img, rc["rois"], rc["phrases"], override_mode="union")
        res_union = pipe._answer(p_union, s)

        p_coords, _ = pipe._build_visual_parts(
            img, rc["rois"], rc["phrases"], override_mode="crops_text_coords"
        )
        res_coords = pipe._answer(p_coords, s)

        append_jsonl(
            log_path,
            {
                "id": s["id"],
                "qid": qid,
                "cycle": int(s["cycle"]),
                "category": s["category"],
                "n_rois": len(rc["rois"]),
                "trust": int(rc["trust"]),
                "min_p": rc["min_p"],
                "union_area": rc["union_area"],
                "fill_ratio": rc["fill_ratio"],
                "t_roi": rc["t_roi"],
                "native_correct": int(nat["correct"]),
                "union_correct": int(res_union["correct"]),
                "coords_correct": int(res_coords["correct"]),
                "v2_union_correct": int(res_union["correct"]) if rc["trust"] else int(nat["correct"]),
                "v2_coords_correct": int(res_coords["correct"]) if rc["trust"] else int(nat["correct"]),
                "tok_native": int(nat["vis_tokens"]),
                "tok_union": int(res_union["vis_tokens"]),
                "tok_coords": int(res_coords["vis_tokens"]),
            },
        )


def aggregate_hr4k(out_dir: Path, num_shards: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        rows.extend(read_jsonl(out_dir / f"hr4k_4cycle_s{sid}.jsonl"))
    df = pd.DataFrame(rows)
    report: Dict[str, Any] = {"n_rows": int(len(df)), "n_qids": int(df["qid"].nunique()), "splits": {}}

    for split_name, sub in [("overall", df), ("single", df[df["category"] == "single"]), ("cross", df[df["category"] == "cross"])]:
        if len(sub) == 0:
            continue
        q_unique = sub.drop_duplicates("qid")
        ua = q_unique["union_area"].dropna()
        mp = q_unique["min_p"].dropna()
        split_rep: Dict[str, Any] = {
            "n_qids": int(len(q_unique)),
            "n_rows": int(len(sub)),
            "trust_rate": round(float(q_unique["trust"].mean()), 4),
            "union_area_quantiles": {
                q: round(float(np.percentile(ua, p)), 4) for q, p in [("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90)]
            }
            if len(ua)
            else {},
            "min_p_median": round(float(mp.median()), 4) if len(mp) else None,
            "acc_native": round(float(sub["native_correct"].mean()), 4),
            "acc_union_all": round(float(sub["union_correct"].mean()), 4),
            "acc_coords_all": round(float(sub["coords_correct"].mean()), 4),
            "acc_v2_union": round(float(sub["v2_union_correct"].mean()), 4),
            "acc_v2_coords": round(float(sub["v2_coords_correct"].mean()), 4),
            "mean_tokens": {
                "native": round(float(sub["tok_native"].mean()), 1),
                "union": round(float(sub["tok_union"].mean()), 1),
                "coords": round(float(sub["tok_coords"].mean()), 1),
            },
            "clustered_vs_native": {
                "union_all": clustered_paired_stats(sub, "native_correct", "union_correct"),
                "coords_all": clustered_paired_stats(sub, "native_correct", "coords_correct"),
                "v2_union": clustered_paired_stats(sub, "native_correct", "v2_union_correct"),
                "v2_coords": clustered_paired_stats(sub, "native_correct", "v2_coords_correct"),
            },
            "clustered_coords_vs_union": clustered_paired_stats(sub, "union_correct", "coords_correct"),
            "offline_cap_sweep": {},
        }

        for cap in [0.25, 0.29, 0.31, 0.35, 0.40, 0.50]:
            sub_c = sub.copy()
            use_union = (sub_c["trust"] == 1) & (sub_c["union_area"].fillna(1.0) <= cap)
            sub_c["cap_to_native"] = np.where(use_union, sub_c["union_correct"], sub_c["native_correct"])
            sub_c["cap_to_coords"] = np.where(
                use_union,
                sub_c["union_correct"],
                np.where(sub_c["trust"] == 1, sub_c["coords_correct"], sub_c["native_correct"]),
            )
            large_mask = (sub_c["trust"] == 1) & (sub_c["union_area"].fillna(0.0) > cap)
            large_sub = sub_c[large_mask]
            split_rep["offline_cap_sweep"][str(cap)] = {
                "n_large_union_qids": int(large_sub["qid"].nunique()),
                "large_union_acc_union": round(float(large_sub["union_correct"].mean()), 4) if len(large_sub) else None,
                "large_union_acc_coords": round(float(large_sub["coords_correct"].mean()), 4) if len(large_sub) else None,
                "large_union_acc_native": round(float(large_sub["native_correct"].mean()), 4) if len(large_sub) else None,
                "overall_cap_to_native": clustered_paired_stats(sub_c, "v2_union_correct", "cap_to_native"),
                "overall_cap_to_coords": clustered_paired_stats(sub_c, "v2_union_correct", "cap_to_coords"),
            }

        report["splits"][split_name] = split_rep

    return report


def run_parallel_stage(stage: str, args: argparse.Namespace, num_gpus: int) -> None:
    procs = []
    for gid in range(num_gpus):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            args.config,
            "--stage",
            stage,
            "--worker",
            "--shard-id",
            str(gid),
            "--num-shards",
            str(num_gpus),
            "--device",
            f"cuda:{gid}",
        ]
        if args.max_samples is not None:
            cmd += ["--max-samples", str(args.max_samples)]
        if args.cycles:
            cmd += ["--cycles"] + [str(c) for c in args.cycles]
        procs.append(subprocess.Popen(cmd))
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise SystemExit(f"Stage {stage} failed with exit codes {codes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Session 2: Oracle Gate -> HR-4K 4-Cycle -> Conditional 3x2 Probe.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--stage", type=str, default="all", choices=["all", "vstar_oracle", "vstar_probe", "hr4k"])
    parser.add_argument("--cycles", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "session2")
    res_dir = ensure_dir(cfg["paths"]["results_dir"])

    if args.worker:
        vlm = QwenVLM(cfg["models"]["vlm_id"], cfg["models"]["dtype"], device=args.device)
        grounder = FlorenceGrounderModel(
            cfg["models"]["grounder_id"],
            cfg["models"]["dtype"],
            device=args.device,
            num_beams=int(cfg["grounding"]["florence_num_beams"]),
            max_new_tokens=int(cfg["grounding"]["florence_max_new_tokens"]),
        )
        pipe = HARIAAGPipeline(vlm, grounder, cfg)
        if args.stage == "vstar_oracle":
            worker_vstar_oracle(pipe, cfg, out_dir, args.shard_id, args.num_shards, max_samples=args.max_samples)
        elif args.stage == "vstar_probe":
            worker_vstar_probe(pipe, cfg, out_dir, args.shard_id, args.num_shards, max_samples=args.max_samples)
        elif args.stage == "hr4k":
            worker_hr4k(pipe, cfg, out_dir, args.cycles, args.shard_id, args.num_shards, max_questions=args.max_samples)
        return

    n_gpus = args.num_gpus or max(1, torch.cuda.device_count())
    print(f"[Session2] Pre-caching datasets and models before spawning {n_gpus} GPU worker(s)...")
    from huggingface_hub import snapshot_download

    snapshot_download(cfg["models"]["vlm_id"])
    snapshot_download(cfg["models"]["grounder_id"])
    if args.stage in ("all", "vstar_oracle", "vstar_probe"):
        load_vstar(cfg["paths"]["data_dir"], seed=int(cfg["seed"]), max_samples=args.max_samples)
    if args.stage in ("all", "hr4k"):
        load_hrbench(
            cfg["paths"]["data_dir"],
            res="4k",
            cycles=args.cycles,
            max_questions=args.max_samples,
            seed=int(cfg["seed"]),
        )

    print(f"[Session2] Orchestrating stage={args.stage} across {n_gpus} GPU(s)...")
    t_all = time.perf_counter()
    report: Dict[str, Any] = {"num_gpus": n_gpus}

    if args.stage in ("all", "vstar_oracle"):
        t0 = time.perf_counter()
        run_parallel_stage("vstar_oracle", args, n_gpus)
        report["vstar_oracle"] = aggregate_vstar_oracle(out_dir, n_gpus)
        report["vstar_oracle"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
        print("\n=== STEP 2A: V*BENCH FALLBACK ORACLE ===")
        print(json.dumps(report["vstar_oracle"], indent=2, ensure_ascii=False))

    if args.stage in ("all", "hr4k"):
        t0 = time.perf_counter()
        run_parallel_stage("hr4k", args, n_gpus)
        report["hr4k_4cycle"] = aggregate_hr4k(out_dir, n_gpus)
        report["hr4k_4cycle"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
        print("\n=== STEP 2B: HR-BENCH 4K (4-CYCLE) ===")
        print(json.dumps(report["hr4k_4cycle"], indent=2, ensure_ascii=False))

    if args.stage == "vstar_probe" or (
        args.stage == "all" and report.get("vstar_oracle", {}).get("ORACLE_PASS_GE_5", False)
    ):
        t0 = time.perf_counter()
        run_parallel_stage("vstar_probe", args, n_gpus)
        report["vstar_probe_3x2"] = aggregate_vstar_probe(out_dir, n_gpus)
        report["vstar_probe_3x2"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
        print("\n=== STEP 2C: V*BENCH FALLBACK 3x2 PROBE ===")
        print(json.dumps(report["vstar_probe_3x2"], indent=2, ensure_ascii=False))
    elif args.stage == "all":
        report["vstar_probe_3x2"] = {"skipped": True, "reason": "oracle_net_fixed < 5"}

    report["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    out_json = res_dir / "session2_gates_summary.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n================ SESSION 2 SUMMARY SAVED TO {out_json} ================")


if __name__ == "__main__":
    main()
