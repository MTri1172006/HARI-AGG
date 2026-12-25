from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter
from scipy.stats import binomtest
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_session3_replication import (
    clustered_paired_stats,
    draw_red_box,
    erase_gt_outside_cand,
    max_gt_iou,
    run_v3_escalation,
)
from src.datasets import load_hrbench, load_vstar
from src.grounder import ground_full_pool
from src.models import FlorenceGrounderModel, QwenVLM
from src.pipeline import HARIAAGPipeline
from src.prompts import question_conditioned_verify_prompt, unary_verify_prompt
from src.utils import (
    append_jsonl,
    box_area_ratio,
    crop_safe,
    ensure_dir,
    expand_box,
    fit_budget,
    iou,
    load_config,
    paired_bootstrap_diff,
    read_jsonl,
    set_seed,
    union_box,
    xywh_to_xyxy,
)


def erase_box_outside_cand_and_gt(
    img: Image.Image,
    blurred_full: Image.Image,
    distractor_xyxy: Sequence[float],
    target_area_px: float,
    cand_xyxy: Sequence[float],
    gt_bboxes_xywh: Sequence[Sequence[float]],
) -> Tuple[Image.Image, float]:
    w, h = img.size
    dx1, dy1, dx2, dy2 = map(float, distractor_xyxy)
    cx, cy = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
    cur_w = max(1.0, dx2 - dx1)
    cur_h = max(1.0, dy2 - dy1)
    aspect = max(0.3, min(3.0, cur_w / cur_h))
    bw = math.sqrt(max(1.0, target_area_px) * aspect)
    bh = max(1.0, target_area_px) / max(1.0, bw)
    bx = [
        max(0.0, cx - 0.5 * bw),
        max(0.0, cy - 0.5 * bh),
        min(float(w), cx + 0.5 * bw),
        min(float(h), cy + 0.5 * bh),
    ]
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle(bx, fill=255)
    draw.rectangle([float(x) for x in cand_xyxy], fill=0)
    for g in gt_bboxes_xywh:
        gx = expand_box(xywh_to_xyxy(g), w, h, margin=0.10, min_pad=12.0)
        draw.rectangle([float(x) for x in gx], fill=0)
    arr = np.asarray(mask, dtype=np.uint8)
    erased_ratio = float((arr > 0).mean())
    return Image.composite(blurred_full, img, mask), erased_ratio


def gt_mask_area_px(gt_bboxes_xywh: Sequence[Sequence[float]], w: int, h: int) -> float:
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for g in gt_bboxes_xywh:
        gx = expand_box(xywh_to_xyxy(g), w, h, margin=0.10, min_pad=12.0)
        draw.rectangle([float(x) for x in gx], fill=255)
    return float((np.asarray(mask, dtype=np.uint8) > 0).sum())


def pick_pool_distractor(
    cand_box: Sequence[float],
    all_image_boxes: Sequence[Sequence[float]],
    gt_bboxes_xywh: Sequence[Sequence[float]],
    gt_area_ratio: float,
    w: int,
    h: int,
) -> Optional[List[float]]:
    best_box = None
    best_diff = float("inf")
    for b in all_image_boxes:
        if iou(b, cand_box) > 1e-6:
            continue
        if max_gt_iou(b, gt_bboxes_xywh) > 1e-6:
            continue
        diff = abs(box_area_ratio(b, w, h) - gt_area_ratio)
        if diff < best_diff:
            best_diff = diff
            best_box = list(b)
    return best_box


def worker_distractor_control(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    shard_id: int,
    num_shards: int,
    max_samples: int | None = None,
) -> None:
    samples = load_vstar(cfg["paths"]["data_dir"], seed=int(cfg["seed"]), max_samples=max_samples)
    shard = [s for idx, s in enumerate(samples) if idx % num_shards == shard_id]
    log_path = out_dir / f"distractor_ctrl_s{shard_id}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [s for s in shard if s["id"] not in done_ids]
    gcfg = cfg["grounding"]

    for s in tqdm(todo, desc=f"DistCtrl[gpu{shard_id}]"):
        img = Image.open(s["image"]).convert("RGB")
        w, h = img.size
        gt_bboxes = s.get("bbox") or []
        if not gt_bboxes:
            continue
        phrases, _ = pipe.extract_targets(s["question"])
        pools: List[Tuple[str, List[Dict[str, Any]]]] = []
        all_boxes: List[List[float]] = []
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
            all_boxes.extend([c["box"] for c in pool])

        # Also query generic object proposals once if pool has too few non-GT objects
        if len(all_boxes) < 3:
            extra_pool, _ = ground_full_pool(
                pipe.grounder,
                img,
                "object",
                k=2,
                overlap=0.15,
                expand_margin=0.05,
                min_pad_px=12.0,
                max_area_ratio=0.35,
                nms_iou_thresh=0.70,
                max_pool=8,
                batch_tiles=True,
                keep_only_first_per_tile=False,
            )
            all_boxes.extend([c["box"] for c in extra_pool])

        gt_px = gt_mask_area_px(gt_bboxes, w, h)
        gt_ratio = gt_px / max(1.0, float(w * h))
        blurred_full = img.filter(ImageFilter.GaussianBlur(radius=max(25, int(round(0.04 * max(w, h))))))
        cands_out: List[Dict[str, Any]] = []

        for ph, pool in pools:
            p_u = unary_verify_prompt(ph)
            p_q = question_conditioned_verify_prompt(s["question"], ph)
            for c in pool:
                b = c["box"]
                if max_gt_iou(b, gt_bboxes) > 1e-6:
                    continue
                # Strict check: expanded crop itself does not touch any GT box
                if any(
                    iou(b, expand_box(xywh_to_xyxy(g), w, h, margin=0.0, min_pad=0.0)) > 1e-6
                    for g in gt_bboxes
                ):
                    continue
                dist_box = pick_pool_distractor(b, all_boxes, gt_bboxes, gt_ratio, w, h)
                if dist_box is None:
                    continue

                crop = fit_budget(crop_safe(img, b), pipe.p_verify, pipe.min_verify)
                mu_t, _ = pipe.vlm.yes_no_margin_single(crop, p_u)
                mq_t, _ = pipe.vlm.yes_no_margin_single(crop, p_q)

                marked_orig = fit_budget(draw_red_box(img, b), pipe.p_low)
                parts_orig = [
                    ("text", "Full image (red box marks candidate region):"),
                    ("img", marked_orig),
                    ("text", "Zoomed candidate region:"),
                    ("img", crop),
                ]
                mu_do, _ = pipe.vlm.yes_no_margin_parts(parts_orig + [("text", p_u)])
                mq_do, _ = pipe.vlm.yes_no_margin_parts(parts_orig + [("text", p_q)])

                erased_dist, dist_ratio = erase_box_outside_cand_and_gt(
                    img, blurred_full, dist_box, gt_px, b, gt_bboxes
                )
                marked_dist = fit_budget(draw_red_box(erased_dist, b), pipe.p_low)
                parts_dist = [
                    ("text", "Full image (red box marks candidate region):"),
                    ("img", marked_dist),
                    ("text", "Zoomed candidate region:"),
                    ("img", crop),
                ]
                mu_dd, _ = pipe.vlm.yes_no_margin_parts(parts_dist + [("text", p_u)])
                mq_dd, _ = pipe.vlm.yes_no_margin_parts(parts_dist + [("text", p_q)])

                erased_gt = erase_gt_outside_cand(img, blurred_full, gt_bboxes, b)
                marked_gt = fit_budget(draw_red_box(erased_gt, b), pipe.p_low)
                parts_gt = [
                    ("text", "Full image (red box marks candidate region):"),
                    ("img", marked_gt),
                    ("text", "Zoomed candidate region:"),
                    ("img", crop),
                ]
                mu_dg, _ = pipe.vlm.yes_no_margin_parts(parts_gt + [("text", p_u)])
                mq_dg, _ = pipe.vlm.yes_no_margin_parts(parts_gt + [("text", p_q)])

                cands_out.append(
                    {
                        "gt_mask_ratio": round(gt_ratio, 5),
                        "dist_mask_ratio": round(dist_ratio, 5),
                        "tight_u": round(mu_t, 4),
                        "dual_orig_u": round(mu_do, 4),
                        "dual_dist_u": round(mu_dd, 4),
                        "dual_gt_u": round(mu_dg, 4),
                        "tight_q": round(mq_t, 4),
                        "dual_orig_q": round(mq_do, 4),
                        "dual_dist_q": round(mq_dd, 4),
                        "dual_gt_q": round(mq_dg, 4),
                    }
                )

        torch.cuda.empty_cache()
        append_jsonl(log_path, {"id": s["id"], "category": s["category"], "candidates": cands_out})


def _paired_cluster_fpr(df: pd.DataFrame, col_a: str, col_b: str) -> Dict[str, Any]:
    a_pos = (df[col_a] >= 0.0).astype(float).values
    b_pos = (df[col_b] >= 0.0).astype(float).values
    cids = df["sample_id"].values
    box_diff = float(b_pos.mean() - a_pos.mean())
    cl_diff, cl_lo, cl_hi = paired_bootstrap_diff(b_pos, a_pos, cluster_ids=cids, n_boot=5000, seed=0)

    g = pd.DataFrame({"cid": cids, "a": a_pos, "b": b_pos}).groupby("cid").mean()
    d = g["b"] - g["a"]
    n_up = int((d > 1e-9).sum())
    n_dn = int((d < -1e-9).sum())
    n_eq = int(len(g) - n_up - n_dn)
    n_disc = n_up + n_dn
    img_sign_p = float(binomtest(min(n_up, n_dn), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    m_diff, m_lo, m_hi = paired_bootstrap_diff(
        df[col_b].values, df[col_a].values, cluster_ids=cids, n_boot=5000, seed=0
    )
    return {
        "box_level_delta_fpr": round(box_diff, 4),
        "image_clustered_delta_fpr": round(cl_diff, 4),
        "image_clustered_delta_fpr_ci95": [round(cl_lo, 4), round(cl_hi, 4)],
        "image_level_sign_counts_up_down_tie": [n_up, n_dn, n_eq],
        "image_level_sign_p": round(img_sign_p, 6),
        "image_clustered_delta_margin": round(m_diff, 3),
        "image_clustered_delta_margin_ci95": [round(m_lo, 3), round(m_hi, 3)],
    }


def aggregate_distractor_control(out_dir: Path, num_shards: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        rows.extend(read_jsonl(out_dir / f"distractor_ctrl_s{sid}.jsonl"))
    flat = []
    for r in rows:
        for c in r["candidates"]:
            cc = dict(c)
            cc["sample_id"] = r["id"]
            flat.append(cc)
    if not flat:
        return {"n_boxes": 0}
    df = pd.DataFrame(flat)
    out: Dict[str, Any] = {
        "n_boxes": int(len(df)),
        "n_images": int(df["sample_id"].nunique()),
        "mean_gt_mask_ratio": round(float(df["gt_mask_ratio"].mean()), 5),
        "mean_dist_mask_ratio": round(float(df["dist_mask_ratio"].mean()), 5),
    }
    for pname, suf in [("unary", "u"), ("mloc", "q")]:
        t, o, d, g = f"tight_{suf}", f"dual_orig_{suf}", f"dual_dist_{suf}", f"dual_gt_{suf}"
        out[pname] = {
            "box_fpr_tight": round(float((df[t] >= 0.0).mean()), 4),
            "box_fpr_dual_gt_mask": round(float((df[g] >= 0.0).mean()), 4),
            "box_fpr_dual_distractor_mask": round(float((df[d] >= 0.0).mean()), 4),
            "box_fpr_dual_orig": round(float((df[o] >= 0.0).mean()), 4),
            "distractor_mask_minus_gt_mask": _paired_cluster_fpr(df, g, d),
            "orig_minus_distractor_mask": _paired_cluster_fpr(df, d, o),
            "orig_minus_gt_mask": _paired_cluster_fpr(df, g, o),
            "gt_mask_minus_tight": _paired_cluster_fpr(df, t, g),
        }
    return out


def worker_hr_fast(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    res: str,
    cycles: Sequence[int],
    shard_id: int,
    num_shards: int,
    max_questions: int | None = None,
) -> None:
    items = load_hrbench(
        cfg["paths"]["data_dir"],
        res=res,
        cycles=list(cycles),
        max_questions=max_questions,
        seed=int(cfg["seed"]),
    )
    qids = sorted({int(it["qid"]) for it in items})
    my_qids = {q for idx, q in enumerate(qids) if idx % num_shards == shard_id}
    shard_items = [it for it in items if int(it["qid"]) in my_qids]

    log_path = out_dir / f"hr_{res}_s{shard_id}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [it for it in shard_items if it["id"] not in done_ids]

    roi_cache: Dict[int, Dict[str, Any]] = {}
    last_path, img = None, None

    for s in tqdm(todo, desc=f"HR-{res}[gpu{shard_id}]"):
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
            t_v3_extra = 0.0
            if not trust:
                v3_esc = 1
                tv0 = time.perf_counter()
                er, _, eok = run_v3_escalation(pipe, img, sr["phrases"], cfg)
                t_v3_extra = time.perf_counter() - tv0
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
                "t_roi": sr["t_roi"],
                "t_v3_extra": t_v3_extra,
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


def aggregate_hr_fast(out_dir: Path, res: str, num_shards: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        rows.extend(read_jsonl(out_dir / f"hr_{res}_s{sid}.jsonl"))
    df = pd.DataFrame(rows)
    report: Dict[str, Any] = {
        "res": res,
        "n_rows": int(len(df)),
        "n_qids": int(df["qid"].nunique()),
        "peak_vram_gb_max": float(df["peak_vram_gb"].max()) if len(df) else 0.0,
        "splits": {},
    }
    for split_name, sub in [("overall", df), ("single", df[df["category"] == "single"]), ("cross", df[df["category"] == "cross"])]:
        if len(sub) == 0:
            continue
        q_u = sub.drop_duplicates("qid")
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
                "native": round(float(sub["tok_native"].mean()), 1),
                "v2_union": round(float(sub["tok_v2_union"].mean()), 1),
                "v2_coords": round(float(sub["tok_v2_coords"].mean()), 1),
                "v3_union": round(float(sub["tok_v3_union"].mean()), 1),
            },
            "clustered_v2_union_vs_native": clustered_paired_stats(sub, "native_correct", "v2_union_correct"),
            "clustered_v2_coords_vs_native": clustered_paired_stats(sub, "native_correct", "v2_coords_correct"),
            "clustered_v3_union_vs_native": clustered_paired_stats(sub, "native_correct", "v3_union_correct"),
            "clustered_v3_vs_v2_union": clustered_paired_stats(sub, "v2_union_correct", "v3_union_correct"),
            "clustered_v2_coords_vs_v2_union": clustered_paired_stats(sub, "v2_union_correct", "v2_coords_correct"),
        }

    if len(df[df["category"] == "single"]) and len(df[df["category"] == "cross"]):
        g_s = df[df["category"] == "single"].groupby("qid")[["v2_coords_correct", "v2_union_correct"]].mean()
        g_c = df[df["category"] == "cross"].groupby("qid")[["v2_coords_correct", "v2_union_correct"]].mean()
        ds = (g_s["v2_coords_correct"] - g_s["v2_union_correct"]).values
        dc = (g_c["v2_coords_correct"] - g_c["v2_union_correct"]).values
        rng = np.random.default_rng(0)
        bs = ds[rng.integers(0, len(ds), size=(5000, len(ds)))].mean(axis=1) - dc[
            rng.integers(0, len(dc), size=(5000, len(dc)))
        ].mean(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        report["single_vs_cross_coords_minus_union_interaction"] = {
            "single_mean": round(float(ds.mean()), 4),
            "cross_mean": round(float(dc.mean()), 4),
            "interaction_diff": round(float(ds.mean() - dc.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
        }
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
            "--res",
            args.res,
            "--worker",
            "--shard-id",
            str(wid),
            "--num-shards",
            str(num_workers),
            "--device",
            f"cuda:{wid}",
        ]
        if args.max_samples is not None:
            cmd += ["--max-samples", str(args.max_samples)]
        if args.cycles:
            cmd += ["--cycles"] + [str(c) for c in args.cycles]
        procs.append(subprocess.Popen(cmd))
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise SystemExit(f"Worker(s) failed with exit codes {codes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Session 4: Distractor-Blur Control & Fast HR-Bench 4K/8K.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--vlm-id", type=str, default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--tag", type=str, default="qwen3_2b")
    parser.add_argument("--task", type=str, required=True, choices=["distractor_ctrl", "hr"])
    parser.add_argument("--res", type=str, default="4k", choices=["4k", "8k"])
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
    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "session4" / args.tag)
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
        if args.task == "distractor_ctrl":
            worker_distractor_control(pipe, cfg, out_dir, args.shard_id, args.num_shards, max_samples=args.max_samples)
        else:
            worker_hr_fast(
                pipe, cfg, out_dir, args.res, args.cycles, args.shard_id, args.num_shards, max_questions=args.max_samples
            )
        return

    n_workers = args.num_gpus if args.num_gpus is not None else max(1, torch.cuda.device_count())
    from huggingface_hub import snapshot_download

    print(f"[Session4/{args.tag}/{args.task}] Pre-caching {args.vlm_id} + Florence-2...")
    snapshot_download(args.vlm_id)
    snapshot_download(cfg["models"]["grounder_id"])
    if args.task == "distractor_ctrl":
        load_vstar(cfg["paths"]["data_dir"], seed=int(cfg["seed"]), max_samples=args.max_samples)
    else:
        load_hrbench(
            cfg["paths"]["data_dir"],
            res=args.res,
            cycles=args.cycles,
            max_questions=args.max_samples,
            seed=int(cfg["seed"]),
        )

    t0 = time.perf_counter()
    run_workers(args, n_workers)
    elapsed = round(time.perf_counter() - t0, 1)

    if args.task == "distractor_ctrl":
        summary = aggregate_distractor_control(out_dir, n_workers)
        out_name = f"session4_{args.tag}_distractor_ctrl_summary.json"
    else:
        summary = aggregate_hr_fast(out_dir, args.res, n_workers)
        out_name = f"session4_{args.tag}_hr{args.res}_summary.json"

    summary["vlm_id"] = args.vlm_id
    summary["tag"] = args.tag
    summary["elapsed_s"] = elapsed

    out_json = res_dir / out_name
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n================ SESSION 4 [{args.tag}/{args.task}/{args.res}] SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"SAVED_TO: {out_json}")


if __name__ == "__main__":
    main()
