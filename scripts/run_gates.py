"""Run the 3 Mandatory Go/No-Go Diagnostic Gates + HR-Bench Cross 2x3 Check on Kaggle/Colab.

Gate 1: Matched-ID Crop Poisoning (n_poison vs n_help + McNemar exact p-value).
Gate 2: Full-Pool Recall@K headroom (removing [:1] from Florence-2 on V*Bench GT boxes).
Gate 3: Verifier AUC (unary p_yes vs question-conditioned FP32 m_loc) + Mixed Tie-Case Count
        + Attention Arbitration Accuracy vs Random Tie-Break vs Legacy p_yes Order.
Bonus : Cross Large-Union View Check (union vs crops_text_coords vs native on HR-Bench 4K).

Usage:
    python scripts/run_gates.py --config configs/default.yaml --benchmarks vstar hr4k
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import load_hrbench, load_vstar
from src.grounder import ground_full_pool
from src.models import FlorenceGrounderModel, QwenVLM
from src.pipeline import HARIAAGPipeline
from src.prompts import extract_referring_span, is_multi_instance_question
from src.utils import (
    append_jsonl,
    box_area_ratio,
    box_cover_gt,
    ensure_dir,
    load_config,
    mcnemar_exact,
    read_jsonl,
    set_seed,
    union_box,
    xywh_to_xyxy,
)
from src.verifier import find_tie_set, score_candidate_pool


def box_hits_any_gt(box_xyxy: List[float], gt_bboxes_xywh: List[List[float]], thresh: float = 0.5) -> int:
    if not gt_bboxes_xywh:
        return 0
    return int(any(box_cover_gt(box_xyxy, xywh_to_xyxy(g)) >= thresh for g in gt_bboxes_xywh))


def run_vstar_gates(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    max_samples: int | None = None,
) -> Dict[str, Any]:
    samples = load_vstar(cfg["paths"]["data_dir"], seed=int(cfg["seed"]), max_samples=max_samples)
    gcfg = cfg["grounding"]
    vcfg = cfg["verification"]

    log_path = out_dir / "gates_vstar_pool.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [s for s in samples if s["id"] not in done_ids]
    print(f"[Gates/V*Bench] Running {len(todo)}/{len(samples)} samples...")

    rng = random.Random(int(cfg["seed"]))

    for s in tqdm(todo, desc="V*Bench Gates"):
        img = Image.open(s["image"]).convert("RGB")
        b1 = pipe.run_global(img, s, pipe.p_low)
        nat = pipe.run_global(img, s, pipe.p_native)
        v2 = pipe.run_hari_v2(img, s)

        phrases = v2["phrases"]
        bypass = is_multi_instance_question(s["question"], phrases)
        gt_bboxes = s.get("bbox") or []

        phrase_records = []
        all_pool_boxes: List[List[float]] = []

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
            all_pool_boxes.extend([c["box"] for c in pool])

            scored_unary, _ = score_candidate_pool(
                pipe.vlm,
                img,
                pool,
                phrase=ph,
                question=s["question"],
                mode="unary",
                verify_max_pixels=pipe.p_verify,
                verify_min_pixels=pipe.min_verify,
                batch_size=int(vcfg["batch_size"]),
            )
            scored_q, _ = score_candidate_pool(
                pipe.vlm,
                img,
                pool,
                phrase=ph,
                question=s["question"],
                mode="question_conditioned",
                verify_max_pixels=pipe.p_verify,
                verify_min_pixels=pipe.min_verify,
                batch_size=int(vcfg["batch_size"]),
            )

            # Align unary scores onto scored_q by box coordinates
            u_map = {tuple(round(x, 1) for x in c["box"]): (c["m_loc"], c["p_yes"]) for c in scored_unary}
            for c in scored_q:
                key = tuple(round(x, 1) for x in c["box"])
                c["unary_m_loc"], c["unary_p_yes"] = u_map.get(key, (float("nan"), float("nan")))
                c["is_gt_hit"] = box_hits_any_gt(c["box"], gt_bboxes)

            passed, tie_set = find_tie_set(
                scored_q,
                tau_margin=float(vcfg["tau_margin"]),
                delta_tie=float(vcfg["delta_tie"]),
            )

            tie_eval = None
            if len(tie_set) >= 2 and not bypass:
                hits_in_tie = [c["is_gt_hit"] for c in tie_set]
                is_mixed_tie = (1 in hits_in_tie) and (0 in hits_in_tie)
                span = extract_referring_span(s["question"], ph)
                winner_attn, densities, _ = pipe.arbitrator.arbitrate_tie(
                    img, s["question"], span, tie_set, cache_generic_for_id=hash(s["image"])
                )
                winner_rand = rng.choice(tie_set)
                winner_unary = max(tie_set, key=lambda c: c["unary_m_loc"])
                tie_eval = {
                    "span": span,
                    "n_tie": len(tie_set),
                    "is_mixed_tie": is_mixed_tie,
                    "attn_hit": int(winner_attn["is_gt_hit"]),
                    "rand_hit": int(winner_rand["is_gt_hit"]),
                    "unary_hit": int(winner_unary["is_gt_hit"]),
                    "mloc_top1_hit": int(tie_set[0]["is_gt_hit"]),
                    "densities": densities,
                }

            phrase_records.append(
                {
                    "phrase": ph,
                    "n_pool": len(pool),
                    "candidates": [
                        {
                            "m_loc": c["m_loc"],
                            "p_yes": c["p_yes"],
                            "unary_m_loc": c["unary_m_loc"],
                            "unary_p_yes": c["unary_p_yes"],
                            "is_gt_hit": c["is_gt_hit"],
                            "src": c["src"],
                        }
                        for c in scored_q
                    ],
                    "tie_eval": tie_eval,
                }
            )

        # Pool-level recall: does the union of all pool boxes cover EVERY GT box?
        pool_all_gt_hit = int(
            bool(gt_bboxes)
            and all(
                any(box_cover_gt(b, xywh_to_xyxy(g)) >= 0.5 for b in all_pool_boxes)
                for g in gt_bboxes
            )
        )

        rec = {
            "id": s["id"],
            "category": s["category"],
            "bypass_tiebreak": bypass,
            "b1_correct": b1["correct"],
            "native_correct": nat["correct"],
            "v2_correct": v2["correct"],
            "v2_route": v2["route"],
            "v2_gt_hit": 0 if pd.isna(v2.get("gt_hit")) else int(v2["gt_hit"]),
            "pool_gt_hit": pool_all_gt_hit,
            "phrases": phrase_records,
        }
        append_jsonl(log_path, rec)

    # ---- Aggregate Gates 1, 2, 3 ----
    rows = read_jsonl(log_path)
    df = pd.DataFrame(rows)

    # Gate 1: Crop Poisoning on matched IDs
    gate1_all_vs_b1 = mcnemar_exact(df["b1_correct"], df["v2_correct"])
    gate1_all_vs_nat = mcnemar_exact(df["native_correct"], df["v2_correct"])
    wrong_roi = df[(df["v2_route"] == "roi_union") & (df["v2_gt_hit"] == 0)]
    gate1_wrong_roi_vs_b1 = (
        mcnemar_exact(wrong_roi["b1_correct"], wrong_roi["v2_correct"]) if len(wrong_roi) else {}
    )
    gate1_wrong_roi_vs_nat = (
        mcnemar_exact(wrong_roi["native_correct"], wrong_roi["v2_correct"]) if len(wrong_roi) else {}
    )

    # Gate 2: Full-Pool Recall@K Headroom
    missed_v2_wrong = df[(df["v2_correct"] == 0) & (df["v2_gt_hit"] == 0)]
    recoverable_by_pool = int((missed_v2_wrong["pool_gt_hit"] == 1).sum())
    gate2 = {
        "v2_top1_gt_hit_rate": float(df["v2_gt_hit"].mean()),
        "pool_gt_hit_rate": float(df["pool_gt_hit"].mean()),
        "n_v2_errors": int((df["v2_correct"] == 0).sum()),
        "n_v2_wrong_and_top1_missed": int(len(missed_v2_wrong)),
        "n_recoverable_in_pool": recoverable_by_pool,
    }

    # Gate 3: Verifier AUC & Mixed-Tie Arbitration
    cand_y, cand_unary, cand_q = [], [], []
    mixed_ties = []
    all_ties = 0
    for r in rows:
        for pr in r["phrases"]:
            for c in pr["candidates"]:
                if not pd.isna(c["unary_m_loc"]):
                    cand_y.append(int(c["is_gt_hit"]))
                    cand_unary.append(float(c["unary_m_loc"]))
                    cand_q.append(float(c["m_loc"]))
            te = pr.get("tie_eval")
            if te is not None:
                all_ties += 1
                if te["is_mixed_tie"]:
                    mixed_ties.append(te)

    auc_unary = float(roc_auc_score(cand_y, cand_unary)) if len(set(cand_y)) == 2 else float("nan")
    auc_q = float(roc_auc_score(cand_y, cand_q)) if len(set(cand_y)) == 2 else float("nan")

    n_mixed = len(mixed_ties)
    attn_acc = float(np.mean([t["attn_hit"] for t in mixed_ties])) if n_mixed else float("nan")
    rand_acc = float(np.mean([t["rand_hit"] for t in mixed_ties])) if n_mixed else float("nan")
    unary_acc = float(np.mean([t["unary_hit"] for t in mixed_ties])) if n_mixed else float("nan")
    mloc_acc = float(np.mean([t["mloc_top1_hit"] for t in mixed_ties])) if n_mixed else float("nan")

    go_pass = (n_mixed >= 10) and (attn_acc > max(rand_acc, unary_acc) + 0.05)
    gate3 = {
        "n_candidates_scored": len(cand_y),
        "auc_unary_p_yes": round(auc_unary, 4),
        "auc_question_m_loc": round(auc_q, 4),
        "n_total_ties": all_ties,
        "n_mixed_ties_with_gt_and_wrong": n_mixed,
        "mixed_tie_attn_acc": round(attn_acc, 4) if n_mixed else None,
        "mixed_tie_rand_acc": round(rand_acc, 4) if n_mixed else None,
        "mixed_tie_unary_acc": round(unary_acc, 4) if n_mixed else None,
        "mixed_tie_mloc_top1_acc": round(mloc_acc, 4) if n_mixed else None,
        "GO_NO_GO_VERDICT": "GO: Proceed with HARI-AAG as primary method"
        if go_pass
        else "CAUTION / PIVOT CHECK: Mixed ties < 10 or attention gain < 5% (check calibration on Visual CoT train or pivot to diagnostic analysis paper)",
    }

    return {
        "gate1_v2_vs_b1_all": gate1_all_vs_b1,
        "gate1_v2_vs_native_all": gate1_all_vs_nat,
        "gate1_wrong_roi_poisoning_vs_b1": gate1_wrong_roi_vs_b1,
        "gate1_wrong_roi_poisoning_vs_native": gate1_wrong_roi_vs_nat,
        "gate2_pool_recall": gate2,
        "gate3_verifier_and_ties": gate3,
    }


def run_hr4k_cross_diagnostic(
    pipe: HARIAAGPipeline,
    cfg: Dict[str, Any],
    out_dir: Path,
    cycles: List[int],
    max_questions: int | None = None,
) -> Dict[str, Any]:
    """Gate 1 (4-cycle Crop Poisoning on HR-Bench 4K) + 1x3 Cross View Check (union/crops+coords/native)."""
    items = load_hrbench(
        cfg["paths"]["data_dir"],
        res="4k",
        cycles=cycles,
        max_questions=max_questions,
        seed=int(cfg["seed"]),
    )
    log_path = out_dir / "gates_hr4k_cross.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [s for s in items if s["id"] not in done_ids]
    print(f"[Gates/HR-4K] Running {len(todo)}/{len(items)} rows (cycles={cycles})...")

    # Cache ROI search per qid across all 4 cyclic permutations to save 4x Florence time
    roi_cache: Dict[int, Dict[str, Any]] = {}
    last_path, img = None, None

    for s in tqdm(todo, desc="HR-4K Gates"):
        if s["image"] != last_path:
            img = Image.open(s["image"]).convert("RGB")
            last_path = s["image"]
        assert img is not None

        if s["qid"] not in roi_cache:
            v2_probe = pipe.run_hari_v2(img, s)
            w, h = img.size
            u_area = (
                box_area_ratio(union_box(v2_probe["rois"], w, h), w, h)
                if v2_probe["rois"]
                else float("nan")
            )
            roi_cache[s["qid"]] = {
                "rois": v2_probe["rois"],
                "phrases": v2_probe["phrases"],
                "min_p": v2_probe["min_p"],
                "union_area": u_area,
            }

        rc = roi_cache[s["qid"]]
        nat = pipe.run_global(img, s, pipe.p_native)
        b1 = pipe.run_global(img, s, pipe.p_low)

        # Evaluate 3 representations on exact same Florence ROIs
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
                "qid": s["qid"],
                "cycle": s["cycle"],
                "category": s["category"],
                "union_area": rc["union_area"],
                "min_p": rc["min_p"],
                "b1_correct": b1["correct"],
                "native_correct": nat["correct"],
                "union_correct": res_union["correct"],
                "crops_coords_correct": res_coords["correct"],
                "tok_native": nat["vis_tokens"],
                "tok_union": res_union["vis_tokens"],
                "tok_coords": res_coords["vis_tokens"],
            },
        )

    df = pd.DataFrame(read_jsonl(log_path))
    cap = float(cfg["cross_policy"]["magnification_area_cap"])
    cross_large = df[(df["category"] == "cross") & (df["union_area"] > cap)]

    return {
        "n_rows": int(len(df)),
        "poisoning_union_vs_native_all": mcnemar_exact(df["native_correct"], df["union_correct"]),
        "poisoning_union_vs_b1_all": mcnemar_exact(df["b1_correct"], df["union_correct"]),
        "cross_large_union_comparison": {
            "n_rows": int(len(cross_large)),
            "area_cap": cap,
            "acc_union": float(cross_large["union_correct"].mean()) if len(cross_large) else None,
            "acc_crops_text_coords": float(cross_large["crops_coords_correct"].mean())
            if len(cross_large)
            else None,
            "acc_native": float(cross_large["native_correct"].mean()) if len(cross_large) else None,
            "tok_union": float(cross_large["tok_union"].mean()) if len(cross_large) else None,
            "tok_coords": float(cross_large["tok_coords"].mean()) if len(cross_large) else None,
            "tok_native": float(cross_large["tok_native"].mean()) if len(cross_large) else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HARI-AAG Go/No-Go Diagnostic Gates.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--benchmarks", nargs="+", default=["vstar"], choices=["vstar", "hr4k"])
    parser.add_argument("--cycles", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "gates")
    res_dir = ensure_dir(cfg["paths"]["results_dir"])

    vlm = QwenVLM(cfg["models"]["vlm_id"], cfg["models"]["dtype"], device=args.device)
    grounder = FlorenceGrounderModel(
        cfg["models"]["grounder_id"],
        cfg["models"]["dtype"],
        device=args.device,
        num_beams=int(cfg["grounding"]["florence_num_beams"]),
        max_new_tokens=int(cfg["grounding"]["florence_max_new_tokens"]),
    )
    pipe = HARIAAGPipeline(vlm, grounder, cfg)

    report: Dict[str, Any] = {}
    if "vstar" in args.benchmarks:
        report["vstar"] = run_vstar_gates(pipe, cfg, out_dir, max_samples=args.max_samples)
    if "hr4k" in args.benchmarks:
        report["hr4k"] = run_hr4k_cross_diagnostic(
            pipe, cfg, out_dir, cycles=args.cycles, max_questions=args.max_samples
        )

    out_json = res_dir / "gates_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\n================ GO / NO-GO DIAGNOSTIC SUMMARY ================")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved full summary to: {out_json}")


if __name__ == "__main__":
    main()
