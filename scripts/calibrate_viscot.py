"""Calibrate (tau_margin, delta_tie, attn_layers) STRICTLY on Visual CoT TRAIN split.

Zero data leakage guarantee: V*Bench, HR-Bench, and Visual CoT test split are NEVER touched here.

Usage:
    python scripts/calibrate_viscot.py \
        --config configs/default.yaml \
        --viscot-train-json ./data/viscot/viscot_363k.json \
        --image-root ./data/viscot/images \
        --max-samples 500 \
        --out-config configs/calibrated.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import load_viscot_split
from src.grounder import ground_full_pool
from src.models import FlorenceGrounderModel, QwenVLM
from src.pipeline import HARIAAGPipeline
from src.prompts import extract_referring_span
from src.utils import box_cover_gt, ensure_dir, load_config, set_seed
from src.verifier import find_tie_set, score_candidate_pool


def resolve_viscot_bbox(bbox: List[float], w: int, h: int) -> List[float]:
    if max(bbox) <= 1.05:
        return [bbox[0] * w, bbox[1] * h, bbox[2] * w, bbox[3] * h]
    return [float(x) for x in bbox]


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate HARI-AAG on Visual CoT train split.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--viscot-train-json", type=str, required=True)
    parser.add_argument("--image-root", type=str, required=True)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--out-config", type=str, default="configs/calibrated.yaml")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    samples = load_viscot_split(
        args.viscot_train_json,
        args.image_root,
        split_name="train",
        max_samples=args.max_samples,
        seed=int(cfg["seed"]),
    )
    print(f"[Calibrate] Loaded {len(samples)} Visual CoT TRAIN samples (strictly held-out from test).")

    vlm = QwenVLM(cfg["models"]["vlm_id"], cfg["models"]["dtype"], device=args.device)
    grounder = FlorenceGrounderModel(
        cfg["models"]["grounder_id"], cfg["models"]["dtype"], device=args.device
    )
    pipe = HARIAAGPipeline(vlm, grounder, cfg)
    gcfg = cfg["grounding"]
    vcfg = cfg["verification"]

    # Step 1: Collect candidate pools & FP32 m_loc scores vs GT boxes
    all_margins: List[float] = []
    all_hits: List[int] = []
    pooled_items: List[Dict[str, Any]] = []

    for s in tqdm(samples, desc="Calibrating m_loc & pools"):
        if not s.get("bbox_xyxy"):
            continue
        img = Image.open(s["image"]).convert("RGB")
        w, h = img.size
        gt_xyxy = resolve_viscot_bbox(s["bbox_xyxy"], w, h)
        phrases, _ = pipe.extract_targets(s["question"])
        if not phrases:
            continue
        ph = phrases[0]
        pool, _ = ground_full_pool(
            grounder,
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
        )
        if not pool:
            continue
        scored, _ = score_candidate_pool(
            vlm,
            img,
            pool,
            phrase=ph,
            question=s["question"],
            mode="question_conditioned",
            verify_max_pixels=pipe.p_verify,
            verify_min_pixels=pipe.min_verify,
            batch_size=int(vcfg["batch_size"]),
        )
        for c in scored:
            hit = int(box_cover_gt(c["box"], gt_xyxy) >= 0.5)
            c["is_gt_hit"] = hit
            all_margins.append(c["m_loc"])
            all_hits.append(hit)
        pooled_items.append({"sample": s, "phrase": ph, "scored": scored})

    # Step 2: Select optimal tau_margin maximizing F1 on GT hit
    best_tau = 0.0
    best_f1 = -1.0
    for tau in np.linspace(-2.0, 4.0, 25):
        preds = [int(m >= tau) for m in all_margins]
        f1 = float(f1_score(all_hits, preds, zero_division=0))
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)

    auc = float(roc_auc_score(all_hits, all_margins)) if len(set(all_hits)) == 2 else float("nan")
    print(f"[Calibrate] m_loc AUC={auc:.4f} | best_tau={best_tau:.2f} (F1={best_f1:.4f})")

    # Step 3: Sweep attention layer triplets and delta_tie on mixed tie cases
    n_layers = len(pipe.arbitrator.decoder_layers)
    layer_candidates = [
        [l, min(n_layers - 1, l + 2)]
        for l in range(max(0, n_layers // 3), max(1, n_layers - 3), 2)
    ]
    delta_candidates = [0.75, 1.25, 1.75, 2.5]

    best_layers = list(cfg["attention"]["layers"])
    best_delta = float(cfg["verification"]["delta_tie"])
    best_tie_score = -1.0

    for delta in delta_candidates:
        mixed_cases = []
        for item in pooled_items:
            _, tie_set = find_tie_set(item["scored"], tau_margin=best_tau, delta_tie=delta)
            hits = [c["is_gt_hit"] for c in tie_set]
            if len(tie_set) >= 2 and (1 in hits) and (0 in hits):
                mixed_cases.append((item, tie_set))
        if not mixed_cases:
            continue
        for layers in layer_candidates:
            correct_cnt = 0
            for item, tie_set in mixed_cases[:100]:
                img = Image.open(item["sample"]["image"]).convert("RGB")
                span = extract_referring_span(item["sample"]["question"], item["phrase"])
                winner, _, _ = pipe.arbitrator.arbitrate_tie(
                    img, item["sample"]["question"], span, tie_set, layers=layers
                )
                correct_cnt += int(winner["is_gt_hit"])
            acc = correct_cnt / min(len(mixed_cases), 100)
            print(f"  delta={delta:.2f} | layers={layers} | mixed_n={len(mixed_cases)} | tie_acc={acc:.3f}")
            if acc > best_tie_score:
                best_tie_score = acc
                best_layers = layers
                best_delta = delta

    out_cfg = copy.deepcopy(cfg)
    out_cfg["verification"]["tau_margin"] = round(best_tau, 3)
    out_cfg["verification"]["delta_tie"] = round(best_delta, 3)
    out_cfg["attention"]["layers"] = best_layers

    out_path = Path(args.out_config)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(out_cfg, f, sort_keys=False)

    summary = {
        "n_samples": len(pooled_items),
        "m_loc_auc": auc,
        "best_tau_margin": best_tau,
        "best_delta_tie": best_delta,
        "best_attention_layers": best_layers,
        "best_mixed_tie_acc": best_tie_score,
    }
    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    with open(res_dir / "calibration_viscot_train.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Calibrate] Saved calibrated config to {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
