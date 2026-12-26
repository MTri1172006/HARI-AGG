from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, roc_curve

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def listwise_ce_loss(margins: "torch.Tensor", pos_idx: int) -> "torch.Tensor":
    target = torch.tensor(int(pos_idx), dtype=torch.long, device=margins.device)
    return F.cross_entropy(margins.unsqueeze(0), target.unsqueeze(0))


def anchor_bce_loss(
    pos_margin: "torch.Tensor",
    neg_margins: "torch.Tensor",
) -> "torch.Tensor":
    pos_loss = F.softplus(-pos_margin)
    if neg_margins.numel() == 0:
        return pos_loss
    neg_loss = F.softplus(neg_margins).mean()
    return 0.5 * (pos_loss + neg_loss)


def causal_monotonicity_hinge(
    m_dist: "torch.Tensor",
    m_gt: "torch.Tensor",
    use_stop_grad: bool = True,
) -> Tuple["torch.Tensor", float, float]:
    ref = m_gt.detach() if use_stop_grad else m_gt
    diff = m_dist - ref
    hinge = F.relu(diff)
    active_frac = float((diff > 0).float().mean().item())
    mean_diff = float(diff.mean().item())
    return hinge.mean(), active_frac, mean_diff


def symmetric_invariance_l2(
    m_dist: "torch.Tensor",
    m_gt: "torch.Tensor",
    use_stop_grad: bool = True,
) -> Tuple["torch.Tensor", float, float]:
    ref = m_gt.detach() if use_stop_grad else m_gt
    diff = m_dist - ref
    loss = (diff * diff).mean()
    active_frac = float((diff > 0).float().mean().item())
    mean_diff = float(diff.mean().item())
    return loss, active_frac, mean_diff


def compute_arm_loss(
    arm: str,
    pool_margins: "torch.Tensor",
    pos_idx: int,
    m_dist: Optional["torch.Tensor"] = None,
    m_gt: Optional["torch.Tensor"] = None,
    alpha_bce: float = 0.25,
    lambda_mono: float = 0.50,
    use_stop_grad: bool = True,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    pos_m = pool_margins[pos_idx]
    neg_mask = torch.ones(pool_margins.shape[0], dtype=torch.bool, device=pool_margins.device)
    neg_mask[pos_idx] = False
    neg_m = pool_margins[neg_mask]

    l_bce = anchor_bce_loss(pos_m, neg_m)
    l_rank = listwise_ce_loss(pool_margins, pos_idx)
    stats: Dict[str, float] = {
        "loss_bce": float(l_bce.item()),
        "loss_rank": float(l_rank.item()),
        "loss_mono": 0.0,
        "hinge_active_frac": 0.0,
        "mean_m_dist": float(m_dist.mean().item()) if m_dist is not None else 0.0,
        "mean_m_gt": float(m_gt.mean().item()) if m_gt is not None else 0.0,
    }

    if arm == "bce_only":
        total = l_bce
    elif arm == "rank_only":
        total = l_rank + alpha_bce * l_bce
    elif arm == "cmi_hinge":
        assert m_dist is not None and m_gt is not None
        l_mono, active, _ = causal_monotonicity_hinge(m_dist, m_gt, use_stop_grad=use_stop_grad)
        stats["loss_mono"] = float(l_mono.item())
        stats["hinge_active_frac"] = active
        total = l_rank + alpha_bce * l_bce + lambda_mono * l_mono
    elif arm == "cmi_l2":
        assert m_dist is not None and m_gt is not None
        l_mono, active, _ = symmetric_invariance_l2(m_dist, m_gt, use_stop_grad=use_stop_grad)
        stats["loss_mono"] = float(l_mono.item())
        stats["hinge_active_frac"] = active
        total = l_rank + alpha_bce * l_bce + lambda_mono * l_mono
    else:
        raise ValueError(f"Unknown training arm: {arm}")

    stats["loss_total"] = float(total.item())
    return total, stats


def threshold_for_target_tpr(pos_scores: Sequence[float], target_tpr: float) -> float:
    arr = np.asarray(pos_scores, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    q = max(0.0, min(1.0, 1.0 - float(target_tpr)))
    return float(np.quantile(arr, q))


def tpr_at_fpr(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    target_fpr: float = 0.05,
) -> Dict[str, float]:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return {"auc": float("nan"), "tpr_at_fpr": float("nan"), "thresh": 0.0}
    y = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])
    s = np.concatenate([pos, neg])
    auc = float(roc_auc_score(y, s))
    fprs, tprs, thresholds = roc_curve(y, s)
    valid = np.where(fprs <= target_fpr + 1e-12)[0]
    idx = int(valid[-1]) if valid.size > 0 else 0
    return {
        "auc": round(auc, 4),
        "tpr_at_fpr": round(float(tprs[idx]), 4),
        "actual_fpr": round(float(fprs[idx]), 4),
        "thresh": round(float(thresholds[idx]), 4),
    }


def matched_tpr_cluster_leakage(
    pos_scores: Sequence[float],
    neg_a_scores: Sequence[float],
    neg_b_scores: Sequence[float],
    neg_image_ids: Sequence[str],
    target_tpr: float,
    n_boot: int = 5000,
    seed: int = 0,
) -> Dict[str, Any]:
    # Evaluates FPR(A) - FPR(B) at the operating threshold achieving target_tpr on positives.
    tau = threshold_for_target_tpr(pos_scores, target_tpr)
    pos_arr = np.asarray(pos_scores, dtype=np.float64)
    a_bin = (np.asarray(neg_a_scores, dtype=np.float64) >= tau).astype(np.float64)
    b_bin = (np.asarray(neg_b_scores, dtype=np.float64) >= tau).astype(np.float64)

    clusters: Dict[str, List[int]] = {}
    for idx, img_id in enumerate(neg_image_ids):
        clusters.setdefault(str(img_id), []).append(idx)

    c_a = np.array([a_bin[idxs].mean() for idxs in clusters.values()], dtype=np.float64)
    c_b = np.array([b_bin[idxs].mean() for idxs in clusters.values()], dtype=np.float64)
    diffs = c_a - c_b

    rng = np.random.default_rng(seed)
    n_c = len(diffs)
    boots = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        boots[k] = diffs[pick].mean()

    lo, hi = np.quantile(boots, [0.025, 0.975])
    higher = int((diffs > 1e-12).sum())
    lower = int((diffs < -1e-12).sum())
    tie = int(n_c - higher - lower)
    p_sign = float(binomtest(higher, higher + lower, 0.5).pvalue) if (higher + lower) > 0 else 1.0

    return {
        "target_tpr": round(float(target_tpr), 4),
        "achieved_tpr": round(float((pos_arr >= tau).mean()), 4),
        "threshold": round(tau, 4),
        "box_fpr_a": round(float(a_bin.mean()), 4),
        "box_fpr_b": round(float(b_bin.mean()), 4),
        "box_delta": round(float(a_bin.mean() - b_bin.mean()), 4),
        "cluster_fpr_a": round(float(c_a.mean()), 4),
        "cluster_fpr_b": round(float(c_b.mean()), 4),
        "cluster_delta": round(float(diffs.mean()), 4),
        "cluster_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "cluster_higher_lower_tie": [higher, lower, tie],
        "cluster_sign_p": round(p_sign, 6),
        "n_boxes": int(len(a_bin)),
        "n_clusters": int(n_c),
    }


_BBOX_RE = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)


def parse_qwen_bbox_output(text: str, width: int, height: int) -> Optional[List[float]]:
    m = _BBOX_RE.search(text or "")
    if not m:
        return None
    coords = [float(m.group(i)) for i in range(1, 5)]
    if max(coords) <= 1.05:
        x1, y1, x2, y2 = coords[0] * width, coords[1] * height, coords[2] * width, coords[3] * height
    elif max(coords) <= 1000.5:
        x1 = coords[0] / 1000.0 * width
        y1 = coords[1] / 1000.0 * height
        x2 = coords[2] / 1000.0 * width
        y2 = coords[3] / 1000.0 * height
    else:
        x1, y1, x2, y2 = coords
    x1, x2 = max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))
    y1, y2 = max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(directory: Path, filenames: Sequence[str], out_name: str = "checksums.sha256") -> Path:
    lines: List[str] = []
    for name in sorted(set(filenames)):
        p = directory / name
        if p.exists() and p.is_file():
            lines.append(f"{sha256_file(p)}  {name}")
    out_path = directory / out_name
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path
