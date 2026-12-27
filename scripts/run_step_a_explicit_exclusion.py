from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy.stats import binomtest
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_session3_replication import box_hits_any_gt, draw_red_box, erase_gt_outside_cand, max_gt_iou
from scripts.run_session4_controls_and_hr4k import (
    _paired_cluster_fpr,
    erase_box_outside_cand_and_gt,
    gt_mask_area_px,
    pick_pool_distractor,
)
from src.cmi_loss import matched_tpr_cluster_leakage, tpr_at_fpr, write_checksums
from src.datasets import load_vstar
from src.grounder import ground_full_pool
from src.models import FlorenceGrounderModel, QwenVLM
from src.pipeline import HARIAAGPipeline
from src.prompts import question_conditioned_verify_prompt
from src.utils import (
    append_jsonl,
    crop_safe,
    ensure_dir,
    expand_box,
    fit_budget,
    iou,
    load_config,
    paired_bootstrap_diff,
    read_jsonl,
    set_seed,
    xywh_to_xyxy,
)


def explicit_exclusion_mloc_prompt(question: str, phrase: str) -> str:
    return (
        f"Question: {question}\n"
        f"Judge only the zoomed crop. Ignore anything elsewhere in the full image. "
        f"Does this zoomed image clearly show the specific '{phrase}' and visual detail "
        f"needed to answer the question? Answer Yes or No."
    )


def _dual_parts(marked_global: Image.Image, crop: Image.Image, prompt_text: str) -> List[Tuple[str, Any]]:
    return [
        ("text", "Full image (red box marks candidate region):"),
        ("img", marked_global),
        ("text", "Zoomed candidate region:"),
        ("img", crop),
        ("text", prompt_text),
    ]


def extract_vstar_manifest(
    cfg: Dict[str, Any],
    manifest_path: Path,
    device: str = "cuda:0",
    dtype: str = "float16",
    max_samples: int | None = None,
) -> List[Dict[str, Any]]:
    if manifest_path.exists():
        rows = read_jsonl(manifest_path)
        if rows:
            return rows

    set_seed(int(cfg["seed"]))
    samples = load_vstar(cfg["paths"]["data_dir"], seed=int(cfg["seed"]), max_samples=max_samples)
    vlm = QwenVLM(cfg["models"]["vlm_id"], dtype, device=device)
    grounder = FlorenceGrounderModel(
        cfg["models"]["grounder_id"],
        dtype,
        device=device,
        num_beams=int(cfg["grounding"]["florence_num_beams"]),
        max_new_tokens=int(cfg["grounding"]["florence_max_new_tokens"]),
    )
    pipe = HARIAAGPipeline(vlm, grounder, cfg)
    gcfg = cfg["grounding"]

    rows: List[Dict[str, Any]] = []
    n_pos_total, n_neg_total = 0, 0
    for s in tqdm(samples, desc="ExtractVStarManifest"):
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
        gt_xyxy = [list(xywh_to_xyxy(g)) for g in gt_bboxes]

        candidates: List[Dict[str, Any]] = []
        for ph, pool in pools:
            for c in pool:
                b = [float(x) for x in c["box"]]
                is_hit = box_hits_any_gt(b, gt_bboxes, thresh=0.5)
                giou = max_gt_iou(b, gt_bboxes)
                if is_hit == 1:
                    candidates.append(
                        {
                            "phrase": ph,
                            "box": b,
                            "is_pos": True,
                            "max_gt_iou": round(giou, 4),
                            "distractor_box": None,
                        }
                    )
                    n_pos_total += 1
                    continue
                if giou > 1e-6:
                    continue
                if any(
                    iou(b, expand_box(xywh_to_xyxy(g), w, h, margin=0.0, min_pad=0.0)) > 1e-6
                    for g in gt_bboxes
                ):
                    continue
                dist_box = pick_pool_distractor(b, all_boxes, gt_bboxes, gt_ratio, w, h)
                if dist_box is None:
                    continue
                candidates.append(
                    {
                        "phrase": ph,
                        "box": b,
                        "is_pos": False,
                        "max_gt_iou": 0.0,
                        "distractor_box": [float(x) for x in dist_box],
                    }
                )
                n_neg_total += 1

        rec = {
            "id": s["id"],
            "image_id": str(s["id"]),
            "category": s["category"],
            "image": str(s["image"]),
            "question": s["question"],
            "expr": s["question"],
            "gt_bboxes_xywh": gt_bboxes,
            "gt_boxes": gt_xyxy,
            "candidates": candidates,
        }
        append_jsonl(manifest_path, rec)
        rows.append(rec)

    del grounder, vlm, pipe
    torch.cuda.empty_cache()
    print(f"MANIFEST_READY: n_images={len(rows)} n_pos={n_pos_total} n_neg={n_neg_total}")
    return rows


def run_stage1_and_stage2(
    cfg: Dict[str, Any],
    manifest: List[Dict[str, Any]],
    out_dir: Path,
    device: str = "cuda:0",
    dtype: str = "float16",
) -> None:
    vlm = QwenVLM(cfg["models"]["vlm_id"], dtype, device=device)
    p_low = int(cfg["budgets"]["global_low_tokens"]) * int(cfg["budgets"]["tok_pixels"])
    p_verify = int(cfg["budgets"]["verify_crop_tokens"]) * int(cfg["budgets"]["tok_pixels"])
    min_verify = int(cfg["budgets"]["min_verify_pixels"])

    s1_path = out_dir / "stage1_boxes.jsonl"
    s2_path = out_dir / "stage2_boxes.jsonl"
    done_s1 = {r["id"] for r in read_jsonl(s1_path)}
    done_s2 = {r["id"] for r in read_jsonl(s2_path)}

    # Stage 1 runs first so a mid-run stop still leaves a complete excl vs orig dist/gt comparison.
    t1 = time.perf_counter()
    for rec in tqdm([r for r in manifest if r["id"] not in done_s1], desc="StepA-Stage1"):
        cands = rec["candidates"]
        if not cands:
            append_jsonl(s1_path, {"id": rec["id"], "boxes": []})
            continue
        img = Image.open(rec["image"]).convert("RGB")
        w, h = img.size
        gt_bboxes = rec["gt_bboxes_xywh"]
        gt_px = gt_mask_area_px(gt_bboxes, w, h)
        gt_ratio = gt_px / max(1.0, float(w * h))
        blurred_full = img.filter(ImageFilter.GaussianBlur(radius=max(25, int(round(0.04 * max(w, h))))))

        out_boxes: List[Dict[str, Any]] = []
        for idx_c, c in enumerate(cands):
            b = c["box"]
            ph = c["phrase"]
            p_excl = explicit_exclusion_mloc_prompt(rec["question"], ph)
            p_orig = question_conditioned_verify_prompt(rec["question"], ph)
            crop = fit_budget(crop_safe(img, b), p_verify, min_verify)

            if c["is_pos"]:
                marked_orig = fit_budget(draw_red_box(img, b), p_low)
                m_excl_orig, _ = vlm.yes_no_margin_parts(_dual_parts(marked_orig, crop, p_excl))
                m_orig_orig, _ = vlm.yes_no_margin_parts(_dual_parts(marked_orig, crop, p_orig))
                out_boxes.append(
                    {
                        "box_idx": idx_c,
                        "is_pos": True,
                        "phrase": ph,
                        "excl_orig": round(float(m_excl_orig), 4),
                        "orig_orig": round(float(m_orig_orig), 4),
                    }
                )
            else:
                erased_dist, dist_ratio = erase_box_outside_cand_and_gt(
                    img, blurred_full, c["distractor_box"], gt_px, b, gt_bboxes
                )
                marked_dist = fit_budget(draw_red_box(erased_dist, b), p_low)
                erased_gt = erase_gt_outside_cand(img, blurred_full, gt_bboxes, b)
                marked_gt = fit_budget(draw_red_box(erased_gt, b), p_low)

                m_excl_dist, _ = vlm.yes_no_margin_parts(_dual_parts(marked_dist, crop, p_excl))
                m_excl_gt, _ = vlm.yes_no_margin_parts(_dual_parts(marked_gt, crop, p_excl))
                m_orig_dist, _ = vlm.yes_no_margin_parts(_dual_parts(marked_dist, crop, p_orig))
                m_orig_gt, _ = vlm.yes_no_margin_parts(_dual_parts(marked_gt, crop, p_orig))

                out_boxes.append(
                    {
                        "box_idx": idx_c,
                        "is_pos": False,
                        "phrase": ph,
                        "gt_mask_ratio": round(gt_ratio, 5),
                        "dist_mask_ratio": round(dist_ratio, 5),
                        "excl_dist": round(float(m_excl_dist), 4),
                        "excl_gt": round(float(m_excl_gt), 4),
                        "orig_dist": round(float(m_orig_dist), 4),
                        "orig_gt": round(float(m_orig_gt), 4),
                    }
                )

        torch.cuda.empty_cache()
        append_jsonl(s1_path, {"id": rec["id"], "boxes": out_boxes})

    s1_summary = summarize_results(out_dir, include_stage2=False, elapsed_s=time.perf_counter() - t1)
    (out_dir / "step_a_stage1_summary.json").write_text(json.dumps(s1_summary, indent=2), encoding="utf-8")
    print("STEP_A_STAGE1_SUMMARY:", json.dumps(s1_summary, indent=2))

    # Stage 2 adds dual_orig on negatives and tight on both positives and negatives.
    t2 = time.perf_counter()
    for rec in tqdm([r for r in manifest if r["id"] not in done_s2], desc="StepA-Stage2"):
        cands = rec["candidates"]
        if not cands:
            append_jsonl(s2_path, {"id": rec["id"], "boxes": []})
            continue
        img = Image.open(rec["image"]).convert("RGB")
        out_boxes = []
        for idx_c, c in enumerate(cands):
            b = c["box"]
            ph = c["phrase"]
            p_excl = explicit_exclusion_mloc_prompt(rec["question"], ph)
            p_orig = question_conditioned_verify_prompt(rec["question"], ph)
            crop = fit_budget(crop_safe(img, b), p_verify, min_verify)
            m_tight, _ = vlm.yes_no_margin_single(crop, p_orig)

            if c["is_pos"]:
                out_boxes.append({"box_idx": idx_c, "is_pos": True, "orig_tight": round(float(m_tight), 4)})
            else:
                marked_orig = fit_budget(draw_red_box(img, b), p_low)
                m_excl_orig, _ = vlm.yes_no_margin_parts(_dual_parts(marked_orig, crop, p_excl))
                m_orig_orig, _ = vlm.yes_no_margin_parts(_dual_parts(marked_orig, crop, p_orig))
                out_boxes.append(
                    {
                        "box_idx": idx_c,
                        "is_pos": False,
                        "orig_tight": round(float(m_tight), 4),
                        "excl_orig": round(float(m_excl_orig), 4),
                        "orig_orig": round(float(m_orig_orig), 4),
                    }
                )

        torch.cuda.empty_cache()
        append_jsonl(s2_path, {"id": rec["id"], "boxes": out_boxes})

    final_summary = summarize_results(out_dir, include_stage2=True, elapsed_s=(time.perf_counter() - t1))
    sum_path = out_dir / "step_a_summary.json"
    sum_path.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    write_checksums(
        out_dir,
        [
            "vstar_323pos_609neg_manifest.jsonl",
            "stage1_boxes.jsonl",
            "stage2_boxes.jsonl",
            "step_a_per_box.jsonl",
            "step_a_summary.json",
        ],
    )
    print("STEP_A_FINAL_SUMMARY:", json.dumps(final_summary, indent=2))
    raw = sum_path.read_bytes()
    b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    print("B64_START:step_a_summary.json")
    print(b64)
    print("B64_END:step_a_summary.json")


def _paired_diff_of_diffs(
    df_neg: pd.DataFrame,
    a1: str,
    b1: str,
    a2: str,
    b2: str,
    tau1: float = 0.0,
    tau2: float = 0.0,
) -> Dict[str, Any]:
    # Computes image-clustered [(a1>=tau1)-(b1>=tau1)] - [(a2>=tau2)-(b2>=tau2)].
    d1 = (df_neg[a1].values >= tau1).astype(float) - (df_neg[b1].values >= tau1).astype(float)
    d2 = (df_neg[a2].values >= tau2).astype(float) - (df_neg[b2].values >= tau2).astype(float)
    cids = df_neg["sample_id"].values
    diff, lo, hi = paired_bootstrap_diff(d1, d2, cluster_ids=cids, n_boot=5000, seed=0)
    g = pd.DataFrame({"cid": cids, "x": d1 - d2}).groupby("cid")["x"].mean()
    up = int((g > 1e-9).sum())
    dn = int((g < -1e-9).sum())
    p = float(binomtest(min(up, dn), up + dn, 0.5).pvalue) if (up + dn) > 0 else 1.0
    return {
        "cluster_delta": round(float(diff), 4),
        "cluster_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "image_up_down_tie": [up, dn, int(len(g) - up - dn)],
        "sign_p": round(p, 6),
    }


def _locked_verdict(ci95: Sequence[float]) -> str:
    lo, hi = float(ci95[0]), float(ci95[1])
    if lo > 0.0:
        return "PERSISTS_WITH_EXPLICIT_EXCLUSION"
    if hi < 0.02:
        return "LARGELY_ELIMINATED_BY_EXPLICIT_EXCLUSION"
    return "INCONCLUSIVE"


def summarize_results(out_dir: Path, include_stage2: bool, elapsed_s: float) -> Dict[str, Any]:
    s1_rows = read_jsonl(out_dir / "stage1_boxes.jsonl")
    s2_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if include_stage2 and (out_dir / "stage2_boxes.jsonl").exists():
        for r in read_jsonl(out_dir / "stage2_boxes.jsonl"):
            for b in r["boxes"]:
                s2_map[(r["id"], int(b["box_idx"]))] = b

    pos_flat: List[Dict[str, Any]] = []
    neg_flat: List[Dict[str, Any]] = []
    merged_path = out_dir / "step_a_per_box.jsonl"
    if include_stage2 and merged_path.exists():
        merged_path.unlink()

    for r in s1_rows:
        sid = r["id"]
        for b in r["boxes"]:
            rec = dict(b)
            rec["sample_id"] = sid
            extra = s2_map.get((sid, int(b["box_idx"])), {})
            for k, v in extra.items():
                if k not in rec:
                    rec[k] = v
            if include_stage2:
                append_jsonl(merged_path, rec)
            if rec["is_pos"]:
                pos_flat.append(rec)
            else:
                neg_flat.append(rec)

    df_pos = pd.DataFrame(pos_flat)
    df_neg = pd.DataFrame(neg_flat)
    if df_pos.empty or df_neg.empty:
        return {"n_pos": len(df_pos), "n_neg": len(df_neg)}

    tpr_orig_0 = float((df_pos["orig_orig"] >= 0.0).mean())
    tpr_excl_0 = float((df_pos["excl_orig"] >= 0.0).mean())

    fixed_excl = _paired_cluster_fpr(df_neg, "excl_gt", "excl_dist")
    fixed_orig = _paired_cluster_fpr(df_neg, "orig_gt", "orig_dist")

    ref_tpr = tpr_orig_0
    mtpr_excl_at_orig = matched_tpr_cluster_leakage(
        df_pos["excl_orig"].values,
        df_neg["excl_dist"].values,
        df_neg["excl_gt"].values,
        df_neg["sample_id"].values,
        target_tpr=ref_tpr,
    )
    mtpr_orig_at_orig = matched_tpr_cluster_leakage(
        df_pos["orig_orig"].values,
        df_neg["orig_dist"].values,
        df_neg["orig_gt"].values,
        df_neg["sample_id"].values,
        target_tpr=ref_tpr,
    )

    out: Dict[str, Any] = {
        "n_pos_boxes": int(len(df_pos)),
        "n_neg_boxes": int(len(df_neg)),
        "n_neg_images": int(df_neg["sample_id"].nunique()),
        "mean_gt_mask_ratio": round(float(df_neg["gt_mask_ratio"].mean()), 5),
        "mean_dist_mask_ratio": round(float(df_neg["dist_mask_ratio"].mean()), 5),
        "elapsed_s": round(float(elapsed_s), 1),
        "fixed_tau0": {
            "tpr_orig_mloc_dual_orig": round(tpr_orig_0, 4),
            "tpr_excl_mloc_dual_orig": round(tpr_excl_0, 4),
            "fpr_orig_dist": round(float((df_neg["orig_dist"] >= 0.0).mean()), 4),
            "fpr_orig_gt": round(float((df_neg["orig_gt"] >= 0.0).mean()), 4),
            "fpr_excl_dist": round(float((df_neg["excl_dist"] >= 0.0).mean()), 4),
            "fpr_excl_gt": round(float((df_neg["excl_gt"] >= 0.0).mean()), 4),
            "orig_mloc_dist_minus_gt": fixed_orig,
            "excl_mloc_dist_minus_gt": fixed_excl,
            "excl_minus_orig_leakage": _paired_diff_of_diffs(
                df_neg, "excl_dist", "excl_gt", "orig_dist", "orig_gt"
            ),
            "verdict_excl_tau0": _locked_verdict(fixed_excl["image_clustered_delta_fpr_ci95"]),
        },
        "matched_tpr_at_orig_default": {
            "reference_tpr": round(ref_tpr, 4),
            "orig_mloc_dist_minus_gt": mtpr_orig_at_orig,
            "excl_mloc_dist_minus_gt": mtpr_excl_at_orig,
            "excl_minus_orig_leakage": _paired_diff_of_diffs(
                df_neg,
                "excl_dist",
                "excl_gt",
                "orig_dist",
                "orig_gt",
                tau1=float(mtpr_excl_at_orig["threshold"]),
                tau2=float(mtpr_orig_at_orig["threshold"]),
            ),
            "verdict_excl_matched_tpr": _locked_verdict(mtpr_excl_at_orig["cluster_ci95"]),
        },
    }

    if include_stage2 and "orig_tight" in df_pos.columns and "excl_orig" in df_neg.columns:
        tpr_tight_0 = float((df_pos["orig_tight"] >= 0.0).mean())
        out["fixed_tau0"]["tpr_tight_mloc"] = round(tpr_tight_0, 4)
        out["fixed_tau0"]["fpr_tight_mloc"] = round(float((df_neg["orig_tight"] >= 0.0).mean()), 4)
        out["fixed_tau0"]["fpr_orig_dual_orig"] = round(float((df_neg["orig_orig"] >= 0.0).mean()), 4)
        out["fixed_tau0"]["fpr_excl_dual_orig"] = round(float((df_neg["excl_orig"] >= 0.0).mean()), 4)
        out["fixed_tau0"]["orig_blur_artifact_orig_minus_dist"] = _paired_cluster_fpr(
            df_neg, "orig_dist", "orig_orig"
        )
        out["fixed_tau0"]["excl_blur_artifact_orig_minus_dist"] = _paired_cluster_fpr(
            df_neg, "excl_dist", "excl_orig"
        )
        out["matched_tpr_at_tight_default"] = {
            "reference_tpr": round(tpr_tight_0, 4),
            "orig_mloc_dist_minus_gt": matched_tpr_cluster_leakage(
                df_pos["orig_orig"].values,
                df_neg["orig_dist"].values,
                df_neg["orig_gt"].values,
                df_neg["sample_id"].values,
                target_tpr=tpr_tight_0,
            ),
            "excl_mloc_dist_minus_gt": matched_tpr_cluster_leakage(
                df_pos["excl_orig"].values,
                df_neg["excl_dist"].values,
                df_neg["excl_gt"].values,
                df_neg["sample_id"].values,
                target_tpr=tpr_tight_0,
            ),
        }
        out["ranking_metrics"] = {
            "tight_mloc": tpr_at_fpr(df_pos["orig_tight"].values, df_neg["orig_tight"].values, 0.05),
            "orig_mloc_dual_orig": tpr_at_fpr(df_pos["orig_orig"].values, df_neg["orig_orig"].values, 0.05),
            "excl_mloc_dual_orig": tpr_at_fpr(df_pos["excl_orig"].values, df_neg["excl_orig"].values, 0.05),
        }

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/default.yaml")
    ap.add_argument("--out_dir", type=str, default="results/step_a_explicit_exclusion")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dtype", type=str, default="float16")
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--manifest_only", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_dir(Path(args.out_dir))
    manifest_path = out_dir / "vstar_323pos_609neg_manifest.jsonl"
    manifest = extract_vstar_manifest(
        cfg, manifest_path, device=args.device, dtype=args.dtype, max_samples=args.max_samples
    )
    if args.manifest_only:
        return
    run_stage1_and_stage2(cfg, manifest, out_dir, device=args.device, dtype=args.dtype)


if __name__ == "__main__":
    main()
