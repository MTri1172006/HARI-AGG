from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import load_hrbench, load_vstar
from src.grounder import build_overlapping_tiles, ground_full_pool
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
    nms_boxes,
    paired_bootstrap_diff,
    read_jsonl,
    roi_metrics,
    set_seed,
    union_box,
    xywh_to_xyxy,
)


def box_hits_any_gt(box_xyxy: Sequence[float], gt_bboxes_xywh: Sequence[Sequence[float]], thresh: float = 0.5) -> int:
    if not gt_bboxes_xywh:
        return 0
    return int(any(box_cover_gt(box_xyxy, xywh_to_xyxy(g)) >= thresh for g in gt_bboxes_xywh))


def max_gt_iou(box_xyxy: Sequence[float], gt_bboxes_xywh: Sequence[Sequence[float]]) -> float:
    if not gt_bboxes_xywh:
        return 0.0
    return float(max(iou(box_xyxy, xywh_to_xyxy(g)) for g in gt_bboxes_xywh))


def draw_red_box(img: Image.Image, box_xyxy: Sequence[float]) -> Image.Image:
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    w, h = vis.size
    lw = max(3, int(round(min(w, h) * 0.005)))
    draw.rectangle([float(x) for x in box_xyxy], outline=(255, 0, 0), width=lw)
    return vis


def erase_gt_outside_cand(
    img: Image.Image,
    blurred_full: Image.Image,
    gt_bboxes_xywh: Sequence[Sequence[float]],
    cand_xyxy: Sequence[float],
) -> Image.Image:
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for g in gt_bboxes_xywh:
        gx = expand_box(xywh_to_xyxy(g), w, h, margin=0.10, min_pad=12.0)
        draw.rectangle([float(x) for x in gx], fill=255)
    # Preserve candidate box pixels untouched for strict causal control
    draw.rectangle([float(x) for x in cand_xyxy], fill=0)
    return Image.composite(blurred_full, img, mask)


def run_v3_escalation(
    pipe: HARIAAGPipeline,
    img: Image.Image,
    phrases: Sequence[str],
    cfg: Dict[str, Any],
) -> Tuple[List[List[float]], List[float], bool]:
    gcfg = cfg["grounding"]
    vcfg = cfg["verification"]
    w, h = img.size
    tiles = build_overlapping_tiles(img, k=3, overlap=float(gcfg["tile_overlap"]))
    tile_imgs = [t[1] for t in tiles]
    rois: List[List[float]] = []
    pys: List[float] = []
    trust_th = float(vcfg["hari_v2_trust_th"])

    for ph in phrases:
        batch_boxes = pipe.grounder.ground_batch(tile_imgs, [ph] * len(tiles), batch_size=4)
        raw_cands: List[Dict[str, Any]] = []
        for (tag, _, x_off, y_off), t_boxes in zip(tiles, batch_boxes):
            for b in t_boxes:
                mapped = [b[0] + x_off, b[1] + y_off, b[2] + x_off, b[3] + y_off]
                eb = expand_box(mapped, w, h, float(gcfg["expand_margin"]), float(gcfg["min_pad_px"]))
                area = box_area_ratio(eb, w, h)
                if area < float(gcfg["max_box_area_ratio"]):
                    raw_cands.append({"box": eb, "src": tag})
        pool = nms_boxes(raw_cands, iou_thresh=float(gcfg["nms_iou_thresh"]), max_keep=12)
        if not pool:
            return [], [], False
        crops = [fit_budget(crop_safe(img, c["box"]), pipe.p_verify, pipe.min_verify) for c in pool]
        p_txt = unary_verify_prompt(ph)
        scores = pipe.vlm.yes_no_margin_batch(crops, [p_txt] * len(crops), batch_size=int(vcfg["batch_size"]))
        best_idx = int(np.argmax([sc[0] for sc in scores]))
        best_py = float(scores[best_idx][1])
        best_box = pool[best_idx]["box"]
        if best_py < trust_th:
            return [], [], False
        if all(iou(best_box, r) < float(gcfg["nms_iou_thresh"]) for r in rois):
            rois.append(best_box)
            pys.append(best_py)

    ok = bool(rois) and min(pys) >= trust_th
    return rois, pys, ok


def worker_vstar_suite(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    shard_id: int,
    num_shards: int,
    max_samples: int | None = None,
) -> None:
    samples = load_vstar(cfg["paths"]["data_dir"], seed=int(cfg["seed"]), max_samples=max_samples)
    shard = [s for idx, s in enumerate(samples) if idx % num_shards == shard_id]
    log_path = out_dir / f"vstar_suite_s{shard_id}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [s for s in shard if s["id"] not in done_ids]

    gcfg = cfg["grounding"]
    vcfg = cfg["verification"]
    tau = float(vcfg["tau_margin"])

    for s in tqdm(todo, desc=f"V*Suite[gpu{shard_id}]"):
        img = Image.open(s["image"]).convert("RGB")
        w, h = img.size
        gt_bboxes = s.get("bbox") or []

        nat = pipe.run_global(img, s, pipe.p_native)
        torch.cuda.empty_cache()

        v2 = pipe.run_hari_v2(img, s)
        phrases = v2["phrases"]

        oracle_correct = int(v2["correct"])
        if v2["route"] == "fallback_native" and gt_bboxes:
            gt_rois = [
                expand_box(xywh_to_xyxy(g), w, h, float(gcfg["expand_margin"]), float(gcfg["min_pad_px"]))
                for g in gt_bboxes
            ]
            p_ora, _ = pipe._build_visual_parts(img, gt_rois, phrases, override_mode="union")
            oracle_correct = int(pipe._answer(p_ora, s)["correct"])

        t_v3 = time.perf_counter()
        v3_escalated = 0
        v3_recovered = 0
        v3_correct = int(v2["correct"])
        v3_route = v2["route"]
        v3_gt_hit = 0 if pd.isna(v2.get("gt_hit")) else int(v2["gt_hit"])
        v3_tok = int(v2["vis_tokens"])
        v3_lat = float(v2["latency"])
        if v2["route"] == "fallback_native":
            v3_escalated = 1
            v3_rois, _, v3_ok = run_v3_escalation(pipe, img, phrases, cfg)
            if v3_ok:
                v3_recovered = 1
                p_v3, v3_route = pipe._build_visual_parts(img, v3_rois, phrases, override_mode="union")
                ans_v3 = pipe._answer(p_v3, s)
                v3_correct = int(ans_v3["correct"])
                v3_tok = int(ans_v3["vis_tokens"])
                rm = roi_metrics(v3_rois, gt_bboxes, img.size)
                v3_gt_hit = 0 if pd.isna(rm.get("gt_hit")) else int(rm["gt_hit"])
            v3_lat = float(v2["latency"]) + (time.perf_counter() - t_v3)

        blurred_full = img.filter(ImageFilter.GaussianBlur(radius=max(25, int(round(0.04 * max(w, h))))))
        cand_records: List[Dict[str, Any]] = []
        phrase_pools: List[Tuple[str, List[Dict[str, Any]]]] = []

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
            if not pool:
                phrase_pools.append((ph, []))
                continue

            crops = [fit_budget(crop_safe(img, c["box"]), pipe.p_verify, pipe.min_verify) for c in pool]
            p_u = unary_verify_prompt(ph)
            p_q = question_conditioned_verify_prompt(s["question"], ph)
            tight_u = pipe.vlm.yes_no_margin_batch(crops, [p_u] * len(crops), batch_size=int(vcfg["batch_size"]))
            tight_q = pipe.vlm.yes_no_margin_batch(crops, [p_q] * len(crops), batch_size=int(vcfg["batch_size"]))

            scored_pool: List[Dict[str, Any]] = []
            for c, crop, (mu_t, _), (mq_t, _) in zip(pool, crops, tight_u, tight_q):
                b = c["box"]
                is_hit = box_hits_any_gt(b, gt_bboxes)
                g_iou = max_gt_iou(b, gt_bboxes)

                marked_orig = fit_budget(draw_red_box(img, b), pipe.p_low)
                parts_base_orig = [
                    ("text", "Full image (red box marks candidate region):"),
                    ("img", marked_orig),
                    ("text", "Zoomed candidate region:"),
                    ("img", crop),
                ]
                mu_do, _ = pipe.vlm.yes_no_margin_parts(parts_base_orig + [("text", p_u)])
                mq_do, _ = pipe.vlm.yes_no_margin_parts(parts_base_orig + [("text", p_q)])

                mu_dm, mq_dm = None, None
                if is_hit == 0 and gt_bboxes:
                    erased = erase_gt_outside_cand(img, blurred_full, gt_bboxes, b)
                    marked_erased = fit_budget(draw_red_box(erased, b), pipe.p_low)
                    parts_base_mask = [
                        ("text", "Full image (red box marks candidate region):"),
                        ("img", marked_erased),
                        ("text", "Zoomed candidate region:"),
                        ("img", crop),
                    ]
                    mu_dm, _ = pipe.vlm.yes_no_margin_parts(parts_base_mask + [("text", p_u)])
                    mq_dm, _ = pipe.vlm.yes_no_margin_parts(parts_base_mask + [("text", p_q)])

                crec = {
                    "box": [round(float(x), 1) for x in b],
                    "src": c["src"],
                    "is_gt_hit": is_hit,
                    "max_gt_iou": round(g_iou, 4),
                    "tight_u": round(float(mu_t), 4),
                    "dual_orig_u": round(float(mu_do), 4),
                    "dual_mask_u": round(float(mu_dm), 4) if mu_dm is not None else None,
                    "tight_q": round(float(mq_t), 4),
                    "dual_orig_q": round(float(mq_do), 4),
                    "dual_mask_q": round(float(mq_dm), 4) if mq_dm is not None else None,
                }
                scored_pool.append(crec)
                cand_records.append(crec)
            phrase_pools.append((ph, scored_pool))

        ans_cache: Dict[Tuple[Tuple[float, ...], ...], int] = {(): int(nat["correct"])}
        downstream: Dict[str, Any] = {}
        for mode_key in ("tight_u", "dual_orig_u", "tight_q", "dual_orig_q"):
            chosen: List[List[float]] = []
            failed = False
            for _, spool in phrase_pools:
                if not spool:
                    failed = True
                    break
                best = max(spool, key=lambda x: x[mode_key])
                if best[mode_key] < tau:
                    failed = True
                    break
                if all(iou(best["box"], r) < float(gcfg["nms_iou_thresh"]) for r in chosen):
                    chosen.append(best["box"])
            if failed or not chosen:
                routed = 0
                corr = int(nat["correct"])
                hit_all = 0
            else:
                routed = 1
                ckey = tuple(tuple(round(x, 1) for x in r) for r in chosen)
                if ckey not in ans_cache:
                    parts_m, _ = pipe._build_visual_parts(img, chosen, phrases, override_mode="union")
                    ans_cache[ckey] = int(pipe._answer(parts_m, s)["correct"])
                corr = ans_cache[ckey]
                hit_all = int(
                    bool(gt_bboxes)
                    and all(any(box_cover_gt(r, xywh_to_xyxy(g)) >= 0.5 for r in chosen) for g in gt_bboxes)
                )
            downstream[mode_key] = {"routed": routed, "correct": corr, "gt_hit": hit_all}

        peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if torch.cuda.is_available() else 0.0
        torch.cuda.empty_cache()

        append_jsonl(
            log_path,
            {
                "id": s["id"],
                "category": s["category"],
                "native_correct": int(nat["correct"]),
                "native_tok": int(nat["vis_tokens"]),
                "v2_correct": int(v2["correct"]),
                "v2_route": v2["route"],
                "v2_gt_hit": 0 if pd.isna(v2.get("gt_hit")) else int(v2["gt_hit"]),
                "v2_tok": int(v2["vis_tokens"]),
                "v2_lat": round(float(v2["latency"]), 3),
                "oracle_correct": oracle_correct,
                "v3_escalated": v3_escalated,
                "v3_recovered": v3_recovered,
                "v3_correct": v3_correct,
                "v3_route": v3_route,
                "v3_gt_hit": v3_gt_hit,
                "v3_tok": v3_tok,
                "v3_lat": round(v3_lat, 3),
                "downstream": downstream,
                "candidates": cand_records,
                "peak_vram_gb": peak_gb,
            },
        )


def _causal_stats(cand_df: pd.DataFrame, prompt_suffix: str) -> Dict[str, Any]:
    tc = f"tight_{prompt_suffix}"
    oc = f"dual_orig_{prompt_suffix}"
    mc = f"dual_mask_{prompt_suffix}"
    res: Dict[str, Any] = {}

    y = cand_df["is_gt_hit"].values
    if len(set(y)) == 2:
        res["auc_tight"] = round(float(roc_auc_score(y, cand_df[tc].values)), 4)
        res["auc_dual_orig"] = round(float(roc_auc_score(y, cand_df[oc].values)), 4)

    gt_sub = cand_df[cand_df["is_gt_hit"] == 1]
    if len(gt_sub):
        res["gt_boxes"] = {
            "n": int(len(gt_sub)),
            "tpr_tight": round(float((gt_sub[tc] >= 0.0).mean()), 4),
            "tpr_dual_orig": round(float((gt_sub[oc] >= 0.0).mean()), 4),
            "mean_m_tight": round(float(gt_sub[tc].mean()), 3),
            "mean_m_dual_orig": round(float(gt_sub[oc].mean()), 3),
        }

    for subset_name, wsub in [
        ("all_wrong_boxes", cand_df[(cand_df["is_gt_hit"] == 0) & cand_df[mc].notna()]),
        ("disjoint_wrong_iou0", cand_df[(cand_df["max_gt_iou"] <= 1e-6) & cand_df[mc].notna()]),
    ]:
        if len(wsub) == 0:
            continue
        t_pos = (wsub[tc] >= 0.0).astype(int).values
        o_pos = (wsub[oc] >= 0.0).astype(int).values
        m_pos = (wsub[mc] >= 0.0).astype(int).values
        cids = wsub["sample_id"].values

        dm_leak, dm_leak_lo, dm_leak_hi = paired_bootstrap_diff(wsub[oc].values, wsub[mc].values, cluster_ids=cids)
        df_leak, df_leak_lo, df_leak_hi = paired_bootstrap_diff(o_pos, m_pos, cluster_ids=cids)
        dm_bias, dm_bias_lo, dm_bias_hi = paired_bootstrap_diff(wsub[mc].values, wsub[tc].values, cluster_ids=cids)
        df_bias, df_bias_lo, df_bias_hi = paired_bootstrap_diff(m_pos, t_pos, cluster_ids=cids)
        dm_tot, dm_tot_lo, dm_tot_hi = paired_bootstrap_diff(wsub[oc].values, wsub[tc].values, cluster_ids=cids)
        df_tot, df_tot_lo, df_tot_hi = paired_bootstrap_diff(o_pos, t_pos, cluster_ids=cids)

        res[subset_name] = {
            "n_boxes": int(len(wsub)),
            "n_samples": int(wsub["sample_id"].nunique()),
            "fpr_tight": round(float(t_pos.mean()), 4),
            "fpr_dual_mask": round(float(m_pos.mean()), 4),
            "fpr_dual_orig": round(float(o_pos.mean()), 4),
            "mean_m_tight": round(float(wsub[tc].mean()), 3),
            "mean_m_dual_mask": round(float(wsub[mc].mean()), 3),
            "mean_m_dual_orig": round(float(wsub[oc].mean()), 3),
            "pure_target_leakage_orig_minus_mask": {
                "delta_margin": round(dm_leak, 3),
                "delta_margin_ci95": [round(dm_leak_lo, 3), round(dm_leak_hi, 3)],
                "delta_fpr": round(df_leak, 4),
                "delta_fpr_ci95": [round(df_leak_lo, 4), round(df_leak_hi, 4)],
                "mcnemar_fpr": mcnemar_exact(m_pos, o_pos),
            },
            "generic_dualview_shift_mask_minus_tight": {
                "delta_margin": round(dm_bias, 3),
                "delta_margin_ci95": [round(dm_bias_lo, 3), round(dm_bias_hi, 3)],
                "delta_fpr": round(df_bias, 4),
                "delta_fpr_ci95": [round(df_bias_lo, 4), round(df_bias_hi, 4)],
                "mcnemar_fpr": mcnemar_exact(t_pos, m_pos),
            },
            "total_inflation_orig_minus_tight": {
                "delta_margin": round(dm_tot, 3),
                "delta_margin_ci95": [round(dm_tot_lo, 3), round(dm_tot_hi, 3)],
                "delta_fpr": round(df_tot, 4),
                "delta_fpr_ci95": [round(df_tot_lo, 4), round(df_tot_hi, 4)],
                "mcnemar_fpr": mcnemar_exact(t_pos, o_pos),
            },
        }
    return res


def aggregate_vstar_suite(out_dir: Path, num_shards: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        rows.extend(read_jsonl(out_dir / f"vstar_suite_s{sid}.jsonl"))
    df = pd.DataFrame(rows)
    fb = df[df["v2_route"] == "fallback_native"]

    oracle_by_cat = {}
    for cat in sorted(fb["category"].unique()):
        sub = fb[fb["category"] == cat]
        oracle_by_cat[cat] = mcnemar_exact(sub["v2_correct"], sub["oracle_correct"])

    v3_by_cat = {}
    for cat in sorted(df["category"].unique()):
        sub = df[df["category"] == cat]
        v3_by_cat[cat] = mcnemar_exact(sub["v2_correct"], sub["v3_correct"])

    flat_cands = []
    for r in rows:
        for c in r["candidates"]:
            cc = dict(c)
            cc["sample_id"] = r["id"]
            cc["category"] = r["category"]
            flat_cands.append(cc)
    cand_df = pd.DataFrame(flat_cands)

    ds_summary: Dict[str, Any] = {}
    for mk in ("tight_u", "dual_orig_u", "tight_q", "dual_orig_q"):
        corr = [r["downstream"][mk]["correct"] for r in rows]
        routed = [r["downstream"][mk]["routed"] for r in rows]
        hits = [r["downstream"][mk]["gt_hit"] for r in rows if r["downstream"][mk]["routed"] == 1]
        ds_summary[mk] = {
            "acc_all": round(float(np.mean(corr)), 4),
            "n_routed": int(sum(routed)),
            "routed_gt_hit": round(float(np.mean(hits)), 4) if hits else None,
            "vs_native": mcnemar_exact(df["native_correct"], corr),
        }
    ds_summary["dual_orig_u_vs_tight_u_all191"] = mcnemar_exact(
        [r["downstream"]["tight_u"]["correct"] for r in rows],
        [r["downstream"]["dual_orig_u"]["correct"] for r in rows],
    )
    ds_summary["dual_orig_q_vs_tight_q_all191"] = mcnemar_exact(
        [r["downstream"]["tight_q"]["correct"] for r in rows],
        [r["downstream"]["dual_orig_q"]["correct"] for r in rows],
    )
    fb_rows = [r for r in rows if r["v2_route"] == "fallback_native"]
    if fb_rows:
        ds_summary["dual_orig_u_vs_tight_u_fallback"] = mcnemar_exact(
            [r["downstream"]["tight_u"]["correct"] for r in fb_rows],
            [r["downstream"]["dual_orig_u"]["correct"] for r in fb_rows],
        )
        ds_summary["dual_orig_q_vs_tight_q_fallback"] = mcnemar_exact(
            [r["downstream"]["tight_q"]["correct"] for r in fb_rows],
            [r["downstream"]["dual_orig_q"]["correct"] for r in fb_rows],
        )

    return {
        "n_samples": int(len(df)),
        "peak_vram_gb_max": float(df["peak_vram_gb"].max()) if len(df) else 0.0,
        "overview": {
            "acc_native": round(float(df["native_correct"].mean()), 4),
            "acc_v2": round(float(df["v2_correct"].mean()), 4),
            "acc_v3_3x3_fallback": round(float(df["v3_correct"].mean()), 4),
            "acc_oracle_on_fallback": round(float(df["oracle_correct"].mean()), 4),
            "mean_tok_native": round(float(df["native_tok"].mean()), 1),
            "mean_tok_v2": round(float(df["v2_tok"].mean()), 1),
            "mean_tok_v3": round(float(df["v3_tok"].mean()), 1),
            "mean_lat_v2": round(float(df["v2_lat"].mean()), 2),
            "mean_lat_v3": round(float(df["v3_lat"].mean()), 2),
        },
        "v2_vs_native": mcnemar_exact(df["native_correct"], df["v2_correct"]),
        "fallback_oracle": {
            "n_fallback": int(len(fb)),
            "overall": mcnemar_exact(fb["v2_correct"], fb["oracle_correct"]) if len(fb) else {},
            "by_category": oracle_by_cat,
        },
        "hari_v3_3x3_fallback": {
            "n_escalated": int(df["v3_escalated"].sum()),
            "n_recovered_roi": int(df["v3_recovered"].sum()),
            "v3_vs_v2_all": mcnemar_exact(df["v2_correct"], df["v3_correct"]),
            "v3_vs_v2_by_category": v3_by_cat,
        },
        "causal_context_leakage": {
            "unary_prompt": _causal_stats(cand_df, "u") if len(cand_df) else {},
            "mloc_prompt": _causal_stats(cand_df, "q") if len(cand_df) else {},
        },
        "downstream_fullpool_verifiers": ds_summary,
    }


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


def worker_hr(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    res: str,
    cycles: Sequence[int],
    include_v3: bool,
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

    log_path = out_dir / f"hr_{res}_4cycle_s{shard_id}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [it for it in shard_items if it["id"] not in done_ids]

    roi_cache: Dict[int, Dict[str, Any]] = {}
    last_path, img = None, None
    trust_th = float(cfg["verification"]["hari_v2_trust_th"])

    for s in tqdm(todo, desc=f"HR-{res}[gpu{shard_id}]"):
        if s["image"] != last_path:
            img = Image.open(s["image"]).convert("RGB")
            last_path = s["image"]
        assert img is not None
        w, h = img.size
        qid = int(s["qid"])

        if qid not in roi_cache:
            v2_probe = pipe.run_hari_v2(img, s)
            rois = v2_probe["rois"]
            min_p = v2_probe["min_p"]
            trust = bool(rois) and (min_p is not None) and (float(min_p) >= trust_th)
            u_area = (
                box_area_ratio(
                    union_box(rois, w, h, float(cfg["grounding"]["expand_margin"]), float(cfg["grounding"]["min_pad_px"])),
                    w,
                    h,
                )
                if rois
                else float("nan")
            )
            v3_rois, v3_trust = rois, trust
            v3_escalated = 0
            if include_v3 and not trust:
                v3_escalated = 1
                er, _, eok = run_v3_escalation(pipe, img, v2_probe["phrases"], cfg)
                if eok:
                    v3_rois, v3_trust = er, True
            roi_cache[qid] = {
                "rois": rois,
                "phrases": v2_probe["phrases"],
                "min_p": min_p,
                "trust": trust,
                "union_area": u_area,
                "v3_rois": v3_rois,
                "v3_trust": v3_trust,
                "v3_escalated": v3_escalated,
            }

        rc = roi_cache[qid]
        nat = pipe.run_global(img, s, pipe.p_native)
        torch.cuda.empty_cache()

        p_union, _ = pipe._build_visual_parts(img, rc["rois"], rc["phrases"], override_mode="union")
        res_union = pipe._answer(p_union, s)

        p_coords, _ = pipe._build_visual_parts(img, rc["rois"], rc["phrases"], override_mode="crops_text_coords")
        res_coords = pipe._answer(p_coords, s)

        v2_u_corr = int(res_union["correct"]) if rc["trust"] else int(nat["correct"])
        v2_c_corr = int(res_coords["correct"]) if rc["trust"] else int(nat["correct"])
        v3_u_corr = v2_u_corr
        if include_v3 and rc["v3_escalated"] and rc["v3_trust"]:
            p_v3, _ = pipe._build_visual_parts(img, rc["v3_rois"], rc["phrases"], override_mode="union")
            v3_u_corr = int(pipe._answer(p_v3, s)["correct"])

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
                "v3_escalated": int(rc["v3_escalated"]),
                "union_area": rc["union_area"],
                "native_correct": int(nat["correct"]),
                "union_correct": int(res_union["correct"]),
                "coords_correct": int(res_coords["correct"]),
                "v2_union_correct": v2_u_corr,
                "v2_coords_correct": v2_c_corr,
                "v3_union_correct": v3_u_corr,
                "tok_native": int(nat["vis_tokens"]),
                "tok_union": int(res_union["vis_tokens"]),
                "tok_coords": int(res_coords["vis_tokens"]),
                "peak_vram_gb": peak_gb,
            },
        )


def aggregate_hr(out_dir: Path, res: str, num_shards: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        rows.extend(read_jsonl(out_dir / f"hr_{res}_4cycle_s{sid}.jsonl"))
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
        q_unique = sub.drop_duplicates("qid")
        report["splits"][split_name] = {
            "n_qids": int(len(q_unique)),
            "n_rows": int(len(sub)),
            "trust_rate_v2": round(float(q_unique["trust"].mean()), 4),
            "trust_rate_v3": round(float(q_unique["v3_trust"].mean()), 4),
            "acc_native": round(float(sub["native_correct"].mean()), 4),
            "acc_v2_union": round(float(sub["v2_union_correct"].mean()), 4),
            "acc_v2_coords": round(float(sub["v2_coords_correct"].mean()), 4),
            "acc_v3_union": round(float(sub["v3_union_correct"].mean()), 4),
            "mean_tokens": {
                "native": round(float(sub["tok_native"].mean()), 1),
                "union": round(float(sub["tok_union"].mean()), 1),
                "coords": round(float(sub["tok_coords"].mean()), 1),
            },
            "clustered_v2_union_vs_native": clustered_paired_stats(sub, "native_correct", "v2_union_correct"),
            "clustered_v2_coords_vs_native": clustered_paired_stats(sub, "native_correct", "v2_coords_correct"),
            "clustered_v3_union_vs_native": clustered_paired_stats(sub, "native_correct", "v3_union_correct"),
            "clustered_v3_vs_v2_union": clustered_paired_stats(sub, "v2_union_correct", "v3_union_correct"),
            "clustered_coords_vs_union": clustered_paired_stats(sub, "v2_union_correct", "v2_coords_correct"),
        }

    # Exact clustered bootstrap for (single coords-union) - (cross coords-union) interaction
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
            "diff": round(float(ds.mean() - dc.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
        }
    return report


def run_parallel(args: argparse.Namespace, num_workers: int) -> None:
    procs = []
    for wid in range(num_workers):
        dev = args.device if num_workers == 1 else f"cuda:{wid}"
        fdev = args.florence_device if num_workers == 1 else f"cuda:{wid}"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            args.config,
            "--vlm-id",
            args.vlm_id,
            "--tag",
            args.tag,
            "--benchmark",
            args.benchmark,
            "--res",
            args.res,
            "--worker",
            "--shard-id",
            str(wid),
            "--num-shards",
            str(num_workers),
            "--device",
            dev,
            "--florence-device",
            fdev,
        ]
        if args.include_v3:
            cmd.append("--include-v3")
        if args.max_samples is not None:
            cmd += ["--max-samples", str(args.max_samples)]
        if args.cycles:
            cmd += ["--cycles"] + [str(c) for c in args.cycles]
        procs.append(subprocess.Popen(cmd))
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise SystemExit(f"Worker(s) failed with exit codes {codes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replication & Causal Context-Leakage Runner.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--vlm-id", type=str, default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--tag", type=str, default="qwen3_2b")
    parser.add_argument("--benchmark", type=str, default="vstar", choices=["vstar", "hr"])
    parser.add_argument("--res", type=str, default="4k", choices=["4k", "8k"])
    parser.add_argument("--cycles", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--include-v3", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--florence-device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "session3" / args.tag)
    res_dir = ensure_dir(cfg["paths"]["results_dir"])

    if args.worker:
        vlm = QwenVLM(args.vlm_id, cfg["models"]["dtype"], device=args.device)
        grounder = FlorenceGrounderModel(
            cfg["models"]["grounder_id"],
            cfg["models"]["dtype"],
            device=args.florence_device,
            num_beams=int(cfg["grounding"]["florence_num_beams"]),
            max_new_tokens=int(cfg["grounding"]["florence_max_new_tokens"]),
        )
        pipe = HARIAAGPipeline(vlm, grounder, cfg)
        if args.benchmark == "vstar":
            worker_vstar_suite(pipe, cfg, out_dir, args.shard_id, args.num_shards, max_samples=args.max_samples)
        else:
            worker_hr(
                pipe,
                cfg,
                out_dir,
                args.res,
                args.cycles,
                args.include_v3,
                args.shard_id,
                args.num_shards,
                max_questions=args.max_samples,
            )
        return

    n_workers = args.num_gpus if args.num_gpus is not None else max(1, torch.cuda.device_count())
    from huggingface_hub import snapshot_download

    print(f"[Session3/{args.tag}] Pre-caching {args.vlm_id} + Florence-2 + {args.benchmark}...")
    snapshot_download(args.vlm_id)
    snapshot_download(cfg["models"]["grounder_id"])
    if args.benchmark == "vstar":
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
    run_parallel(args, n_workers)
    elapsed = round(time.perf_counter() - t0, 1)

    if args.benchmark == "vstar":
        summary = aggregate_vstar_suite(out_dir, n_workers)
        out_name = f"session3_{args.tag}_vstar_summary.json"
    else:
        summary = aggregate_hr(out_dir, args.res, n_workers)
        out_name = f"session3_{args.tag}_hr{args.res}_summary.json"

    summary["vlm_id"] = args.vlm_id
    summary["tag"] = args.tag
    summary["num_workers"] = n_workers
    summary["elapsed_s"] = elapsed

    out_json = res_dir / out_name
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n================ SESSION 3 [{args.tag}/{args.benchmark}] SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"SAVED_TO: {out_json}")


if __name__ == "__main__":
    main()
