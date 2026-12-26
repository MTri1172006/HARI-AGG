from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_cmi_lora import CMIVerifierModel, _dual_parts
from src.cmi_data import draw_red_box
from src.cmi_loss import matched_tpr_cluster_leakage
from src.utils import crop_safe, fit_budget, load_config, read_jsonl


def inspect_vstar_operating_points(jsonl_path: Path) -> None:
    rows = read_jsonl(jsonl_path)
    pos = [r["m_orig"] for r in rows if r["is_pos"]]
    negs = [r for r in rows if (not r["is_pos"]) and r["m_dist"] is not None]
    nd = [r["m_dist"] for r in negs]
    ng = [r["m_gt"] for r in negs]
    no = [r["m_orig"] for r in negs]
    imgs = [r["image_id"] for r in negs]
    diff = np.asarray(nd) - np.asarray(ng)
    print(
        "VSTAR_CONTINUOUS:",
        json.dumps(
            {
                "n_pos": len(pos),
                "n_neg": len(negs),
                "mean_pos": round(float(np.mean(pos)), 4),
                "mean_m_orig": round(float(np.mean(no)), 4),
                "mean_m_dist": round(float(np.mean(nd)), 4),
                "mean_m_gt": round(float(np.mean(ng)), 4),
                "mean_dist_minus_gt": round(float(np.mean(diff)), 4),
                "median_dist_minus_gt": round(float(np.median(diff)), 4),
                "frac_dist_gt_gt": round(float(np.mean(diff > 0)), 4),
            }
        ),
    )
    for tpr in (0.4396, 0.60, 0.68, 0.728, 0.75, 0.80, 0.85):
        lk = matched_tpr_cluster_leakage(pos, nd, ng, imgs, target_tpr=tpr, n_boot=2000, seed=0)
        print(
            f"  TPR={tpr:.4f} (tau={lk['threshold']:+.3f}): "
            f"box_delta={lk['box_delta']:+.4f}, cluster_delta={lk['cluster_delta']:+.4f} "
            f"CI={lk['cluster_ci95']} H/L/T={lk['cluster_higher_lower_tie']} p={lk['cluster_sign_p']}"
        )


def test_batch_parity(cfg_path: str, train_manifest: Path) -> None:
    cfg = load_config(cfg_path)
    recs = read_jsonl(train_manifest)
    rec = recs[0]
    img = Image.open(rec["image"]).convert("RGB")
    boxes = [rec["gt_box"]] + list(rec["neg_boxes"])[:3]
    parts = [
        _dual_parts(
            fit_budget(draw_red_box(img, b), int(cfg["budgets"]["global_max_pixels"])),
            fit_budget(crop_safe(img, b), int(cfg["budgets"]["crop_max_pixels"]), int(cfg["budgets"]["crop_min_pixels"])),
            rec["expr"],
        )
        for b in boxes
    ]
    v = CMIVerifierModel(cfg["model"]["vlm_id"], dtype=cfg["model"]["dtype"], device=cfg["model"]["device"])
    t0 = time.perf_counter()
    singles = [v.margin_eval(p) for p in parts]
    t1 = time.perf_counter()
    batched = v.margins_eval_batch(parts, batch_size=len(parts))
    t2 = time.perf_counter()
    diffs = [abs(a - b) for a, b in zip(singles, batched)]
    print(
        "BATCH_PARITY:",
        json.dumps(
            {
                "n": len(parts),
                "singles": [round(x, 4) for x in singles],
                "batched": [round(x, 4) for x in batched],
                "max_abs_diff": round(max(diffs), 5),
                "single_s": round(t1 - t0, 3),
                "batch_s": round(t2 - t1, 3),
                "speedup": round((t1 - t0) / max(1e-6, t2 - t1), 2),
                "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
        ),
    )


if __name__ == "__main__":
    vstar_p = Path("results/phase2_cmi/zeroshot_vstar_boxes.jsonl")
    if vstar_p.exists():
        inspect_vstar_operating_points(vstar_p)
    train_p = Path("data/cmi_phase2/train_disjoint.jsonl")
    if train_p.exists():
        test_batch_parity("configs/cmi_lora.yaml", train_p)
