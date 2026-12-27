from __future__ import annotations

import argparse
import base64
import json
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cmi_loss import threshold_for_target_tpr, tpr_at_fpr, write_checksums
from src.utils import read_jsonl


def _cluster_leakage_vector(
    boxes: Sequence[Dict[str, Any]],
    target_tpr: float,
) -> Tuple[List[str], np.ndarray, np.ndarray, float, float]:
    pos = np.array([b["m_orig"] for b in boxes if b["is_pos"]], dtype=np.float64)
    negs = [b for b in boxes if (not b["is_pos"]) and b.get("m_dist") is not None and b.get("m_gt") is not None]
    tau = threshold_for_target_tpr(pos, target_tpr)
    auc = float(tpr_at_fpr(pos, [b["m_orig"] for b in negs])["auc"])

    by_img_bin: Dict[str, List[float]] = {}
    by_img_cont: Dict[str, List[float]] = {}
    for b in negs:
        k = str(b["image_id"])
        by_img_bin.setdefault(k, []).append(float(b["m_dist"] >= tau) - float(b["m_gt"] >= tau))
        by_img_cont.setdefault(k, []).append(float(b["m_dist"]) - float(b["m_gt"]))
    img_ids = sorted(by_img_bin.keys())
    vec_bin = np.array([float(np.mean(by_img_bin[k])) for k in img_ids], dtype=np.float64)
    vec_cont = np.array([float(np.mean(by_img_cont[k])) for k in img_ids], dtype=np.float64)
    return img_ids, vec_bin, vec_cont, auc, tau


def _paired_boot(diffs: np.ndarray, n_boot: int, seed: int = 0) -> Tuple[float, float, List[int], float]:
    rng = np.random.default_rng(seed)
    n_c = len(diffs)
    boots = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        boots[k] = diffs[pick].mean()
    lo, hi = np.quantile(boots, [0.025, 0.975])
    lower = int((diffs < -1e-12).sum())
    higher = int((diffs > 1e-12).sum())
    p_sign = float(binomtest(min(lower, higher), lower + higher, 0.5).pvalue) if (lower + higher) > 0 else 1.0
    return float(lo), float(hi), [lower, higher, int(n_c - lower - higher)], p_sign


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="results/phase2_cmi")
    ap.add_argument("--suite", type=str, default="vstar")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n_boot", type=int, default=5000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    zs_sum = json.loads((out_dir / f"zeroshot_{args.suite}_summary.json").read_text(encoding="utf-8"))
    target_tpr = float(zs_sum["default_tpr_dual"])

    cmi_vecs: List[np.ndarray] = []
    rank_vecs: List[np.ndarray] = []
    cmi_cont_vecs: List[np.ndarray] = []
    rank_cont_vecs: List[np.ndarray] = []
    cmi_aucs: List[float] = []
    rank_aucs: List[float] = []

    for s in args.seeds:
        c_boxes = read_jsonl(out_dir / f"cmi_hinge_s{s}_{args.suite}_boxes.jsonl")
        r_boxes = read_jsonl(out_dir / f"rank_only_s{s}_{args.suite}_boxes.jsonl")
        ids_c, vc, vcc, auc_c, _ = _cluster_leakage_vector(c_boxes, target_tpr)
        ids_r, vr, vrc, auc_r, _ = _cluster_leakage_vector(r_boxes, target_tpr)
        assert ids_c == ids_r
        cmi_vecs.append(vc)
        rank_vecs.append(vr)
        cmi_cont_vecs.append(vcc)
        rank_cont_vecs.append(vrc)
        cmi_aucs.append(auc_c)
        rank_aucs.append(auc_r)

    cmi_mean = np.mean(np.stack(cmi_vecs, axis=0), axis=0)
    rank_mean = np.mean(np.stack(rank_vecs, axis=0), axis=0)
    diffs = cmi_mean - rank_mean
    lo, hi, hlt, p_sign = _paired_boot(diffs, args.n_boot, seed=0)

    cmi_cont = np.mean(np.stack(cmi_cont_vecs, axis=0), axis=0)
    rank_cont = np.mean(np.stack(rank_cont_vecs, axis=0), axis=0)
    cont_diffs = cmi_cont - rank_cont
    c_lo, c_hi, c_hlt, c_p = _paired_boot(cont_diffs, args.n_boot, seed=1)

    auc_cmi = float(np.mean(cmi_aucs))
    auc_rank = float(np.mean(rank_aucs))
    passed = bool(hi < 0.0 and (auc_cmi >= auc_rank - 0.010))

    report = {
        "suite": args.suite,
        "seeds": args.seeds,
        "reference_tpr_zeroshot_dual": round(target_tpr, 4),
        "n_clusters": int(len(diffs)),
        "cmi_hinge_seed_avg_leakage": round(float(cmi_mean.mean()), 4),
        "rank_only_seed_avg_leakage": round(float(rank_mean.mean()), 4),
        "primary_diff_cmi_minus_rank": round(float(diffs.mean()), 4),
        "primary_ci95": [round(lo, 4), round(hi, 4)],
        "clusters_cmi_lower_higher_tie": hlt,
        "sign_p": round(p_sign, 6),
        "continuous_cmi_mean_margin_gap": round(float(cmi_cont.mean()), 4),
        "continuous_rank_mean_margin_gap": round(float(rank_cont.mean()), 4),
        "continuous_diff_cmi_minus_rank": round(float(cont_diffs.mean()), 4),
        "continuous_ci95": [round(c_lo, 4), round(c_hi, 4)],
        "continuous_clusters_cmi_lower_higher_tie": c_hlt,
        "continuous_sign_p": round(c_p, 6),
        "cmi_hinge_seed_aucs": [round(x, 4) for x in cmi_aucs],
        "rank_only_seed_aucs": [round(x, 4) for x in rank_aucs],
        "auc_diff_cmi_minus_rank": round(auc_cmi - auc_rank, 4),
        "PRIMARY_VERDICT": "PASS" if passed else "FAIL_KILL",
    }
    out_p = out_dir / f"primary_comparison_{args.suite}.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_checksums(out_dir, [out_p.name], out_name=f"primary_{args.suite}.sha256")
    print("PHASE2_PRIMARY_REPORT:", json.dumps(report, indent=2))
    b64 = base64.b64encode(zlib.compress(out_p.read_bytes(), level=9)).decode("ascii")
    print(f"B64_START:{out_p.name}")
    print(b64)
    print(f"B64_END:{out_p.name}")


if __name__ == "__main__":
    main()
