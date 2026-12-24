"""Utility helpers: config loading, image resizing, bounding-box math, NMS, metrics, statistics."""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.stats import binomtest


def load_config(path: str | Path) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: str | Path, record: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
        f.flush()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def fit_budget(img: Image.Image, max_pixels: int, min_pixels: int = 0) -> Image.Image:
    """Resize PIL image preserving aspect ratio so pixel count stays in [min_pixels, max_pixels]."""
    w, h = img.size
    p = w * h
    if p <= 0:
        return img
    if p > max_pixels:
        s = math.sqrt(max_pixels / p)
    elif min_pixels > 0 and p < min_pixels:
        s = math.sqrt(min_pixels / p)
    else:
        return img
    nw = max(32, round(w * s))
    nh = max(32, round(h * s))
    return img.resize((nw, nh), Image.BICUBIC)


def expand_box(
    box: Sequence[float],
    w: int,
    h: int,
    margin: float = 0.10,
    min_pad: float = 24.0,
) -> List[float]:
    """Expand xyxy box by relative margin (at least min_pad px) clipped to image bounds."""
    x1, y1, x2, y2 = map(float, box)
    px = max((x2 - x1) * margin, min_pad)
    py = max((y2 - y1) * margin, min_pad)
    return [
        max(0.0, x1 - px),
        max(0.0, y1 - py),
        min(float(w), x2 + px),
        min(float(h), y2 + py),
    ]


def union_box(
    rois: Sequence[Sequence[float]],
    w: int,
    h: int,
    margin: float = 0.10,
    min_pad: float = 24.0,
) -> List[float]:
    x1 = min(b[0] for b in rois)
    y1 = min(b[1] for b in rois)
    x2 = max(b[2] for b in rois)
    y2 = max(b[3] for b in rois)
    return expand_box([x1, y1, x2, y2], w, h, margin=margin, min_pad=min_pad)


def box_area_ratio(box: Sequence[float], w: int, h: int) -> float:
    bw = max(0.0, float(box[2]) - float(box[0]))
    bh = max(0.0, float(box[3]) - float(box[1]))
    denom = float(w * h)
    return (bw * bh) / denom if denom > 0 else 0.0


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    iy = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    inter = ix * iy
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_boxes(
    candidates: List[Dict[str, Any]],
    iou_thresh: float = 0.70,
    score_key: Optional[str] = None,
    max_keep: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Greedy NMS over candidate dicts containing 'box' (xyxy)."""
    if not candidates:
        return []
    ordered = list(candidates)
    if score_key is not None:
        ordered.sort(key=lambda c: float(c.get(score_key, 0.0)), reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        b = cand["box"]
        if all(iou(b, k["box"]) < iou_thresh for k in kept):
            kept.append(cand)
            if max_keep is not None and len(kept) >= max_keep:
                break
    return kept


def xywh_to_xyxy(bbox_xywh: Sequence[float]) -> List[float]:
    x, y, bw, bh = map(float, bbox_xywh)
    return [x, y, x + bw, y + bh]


def box_cover_gt(roi_xyxy: Sequence[float], gt_xyxy: Sequence[float]) -> float:
    """Fraction of GT box area covered by roi_xyxy."""
    ga = max(0.0, gt_xyxy[2] - gt_xyxy[0]) * max(0.0, gt_xyxy[3] - gt_xyxy[1])
    if ga <= 0:
        return 0.0
    ix = max(0.0, min(roi_xyxy[2], gt_xyxy[2]) - max(roi_xyxy[0], gt_xyxy[0]))
    iy = max(0.0, min(roi_xyxy[3], gt_xyxy[3]) - max(roi_xyxy[1], gt_xyxy[1]))
    return (ix * iy) / ga


def roi_metrics(
    rois: Optional[Sequence[Sequence[float]]],
    gt_bboxes_xywh: Optional[Sequence[Sequence[float]]],
    wh: Tuple[int, int],
    hit_thresh: float = 0.50,
) -> Dict[str, float]:
    """Evaluate ROI set against GT bboxes ([x, y, w, h] format as in V*Bench)."""
    nan_res = {"gt_cover": float("nan"), "gt_hit": float("nan"), "roi_area_ratio": float("nan")}
    if not rois or not gt_bboxes_xywh:
        return nan_res
    gts = [xywh_to_xyxy(g) for g in gt_bboxes_xywh]
    covers = [max(box_cover_gt(r, g) for r in rois) for g in gts]
    total_area = sum(box_area_ratio(r, wh[0], wh[1]) for r in rois)
    return {
        "gt_cover": float(np.mean(covers)),
        "gt_hit": float(all(c >= hit_thresh for c in covers)),
        "roi_area_ratio": float(total_area),
    }


def crop_safe(img: Image.Image, box: Sequence[float]) -> Image.Image:
    w, h = img.size
    x1 = max(0, min(w - 1, int(round(box[0]))))
    y1 = max(0, min(h - 1, int(round(box[1]))))
    x2 = max(x1 + 1, min(w, int(round(box[2]))))
    y2 = max(y1 + 1, min(h, int(round(box[3]))))
    return img.crop((x1, y1, x2, y2))


def format_box_norm(box: Sequence[float], w: int, h: int) -> str:
    """Normalized [x1, y1, x2, y2] in [0, 1000] integer coords (Qwen convention)."""
    x1 = int(round(1000.0 * box[0] / max(1, w)))
    y1 = int(round(1000.0 * box[1] / max(1, h)))
    x2 = int(round(1000.0 * box[2] / max(1, w)))
    y2 = int(round(1000.0 * box[3] / max(1, h)))
    return f"[{x1}, {y1}, {x2}, {y2}]"


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    cluster_ids: Optional[Sequence[Any]] = None,
    n_boot: int = 5000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Paired bootstrap CI for mean(a - b), optionally clustered by question id (e.g., HR-Bench 4 cycles)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if cluster_ids is not None:
        buckets: Dict[Any, List[float]] = {}
        for cid, val in zip(cluster_ids, diff):
            buckets.setdefault(cid, []).append(float(val))
        diff = np.asarray([np.mean(v) for v in buckets.values()], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bs = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def mcnemar_exact(correct_before: Sequence[int], correct_after: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided McNemar test on matched binary outcomes.

    n_poison: before=1, after=0 (adding crop hurt)
    n_help:   before=0, after=1 (adding crop helped)
    """
    before = np.asarray(correct_before, dtype=int)
    after = np.asarray(correct_after, dtype=int)
    assert len(before) == len(after), "Matched arrays must have equal length"
    n_poison = int(((before == 1) & (after == 0)).sum())
    n_help = int(((before == 0) & (after == 1)).sum())
    n_discord = n_poison + n_help
    pval = float(binomtest(min(n_poison, n_help), n_discord, 0.5).pvalue) if n_discord > 0 else 1.0
    return {
        "n_total": int(len(before)),
        "acc_before": float(before.mean()) if len(before) else float("nan"),
        "acc_after": float(after.mean()) if len(after) else float("nan"),
        "n_poison": n_poison,
        "n_help": n_help,
        "net_gain": n_help - n_poison,
        "p_value": pval,
    }


def shard_list(items: Sequence[Any], shard_id: int, num_shards: int) -> List[Any]:
    if num_shards <= 1:
        return list(items)
    return [item for idx, item in enumerate(items) if idx % num_shards == shard_id]
