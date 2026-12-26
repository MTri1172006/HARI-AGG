from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .utils import box_area_ratio, crop_safe, expand_box, fit_budget, iou

_SUPERLATIVE_RE = re.compile(
    r"\b("
    r"tallest|shortest|biggest|largest|smallest|longest|widest|nearest|closest|"
    r"furthest|farthest|leftmost|rightmost|topmost|bottommost|highest|lowest|"
    r"frontmost|rearmost|most|least|first|second|third|fourth|fifth|last|"
    r"middle|center|central|farthest|closest|only|left\s+most|right\s+most|"
    r"on\s+the\s+(far\s+)?(left|right)|in\s+the\s+(middle|center|front|back)|"
    r"next\s+to|behind|in\s+front\s+of|between"
    r")\b",
    flags=re.IGNORECASE,
)


def is_superlative_or_ordinal(expr: str) -> bool:
    return bool(_SUPERLATIVE_RE.search(expr or ""))


def dual_view_ref_prompt(expr: str) -> str:
    return (
        f"Image 1 shows the full scene with a red bounding box marking one candidate object. "
        f"Image 2 is a zoomed crop of that exact red box. "
        f'Does the red-boxed candidate match the description "{expr}"? Answer Yes or No.'
    )


def tight_ref_prompt(expr: str) -> str:
    return (
        f'Does this cropped image show the object described as "{expr}"? '
        f"Answer Yes or No."
    )


def direct_grounding_prompt(expr: str) -> str:
    return (
        f'Locate "{expr}" in this image and output its bounding box as '
        f"[x1, y1, x2, y2] in 0-1000 normalized coordinates. Output only the box."
    )


def filter_disjoint_train_records(
    train_records: Sequence[Dict[str, Any]],
    eval_image_ids: Iterable[Any],
    image_id_key: str = "image_id",
) -> Tuple[List[Dict[str, Any]], int]:
    forbidden: Set[str] = {str(x) for x in eval_image_ids if x is not None}
    kept: List[Dict[str, Any]] = []
    removed = 0
    for rec in train_records:
        img_id = str(rec.get(image_id_key, ""))
        if img_id and img_id in forbidden:
            removed += 1
            continue
        kept.append(rec)
    return kept, removed


def assert_disjoint_splits(
    train_records: Sequence[Dict[str, Any]],
    eval_records_list: Sequence[Sequence[Dict[str, Any]]],
    image_id_key: str = "image_id",
) -> None:
    train_ids = {str(r[image_id_key]) for r in train_records if r.get(image_id_key) is not None}
    eval_ids: Set[str] = set()
    for split in eval_records_list:
        for r in split:
            if r.get(image_id_key) is not None:
                eval_ids.add(str(r[image_id_key]))
    overlap = train_ids & eval_ids
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(f"Train/eval image_id leakage detected ({len(overlap)} IDs, e.g. {sample})")


def draw_red_box(img: Image.Image, box_xyxy: Sequence[float], width: int = 4) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    for k in range(max(1, width)):
        draw.rectangle([x1 - k, y1 - k, x2 + k, y2 + k], outline=(255, 30, 30))
    return out


def _blur_image(img: Image.Image, radius_frac: float = 0.025, min_radius: float = 12.0) -> Image.Image:
    w, h = img.size
    radius = max(min_radius, radius_frac * min(w, h))
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def mask_boxes_outside_cand(
    img: Image.Image,
    blurred_full: Image.Image,
    target_boxes_xyxy: Sequence[Sequence[float]],
    cand_xyxy: Sequence[float],
    margin: float = 0.10,
    min_pad: float = 12.0,
) -> Tuple[Image.Image, float]:
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for b in target_boxes_xyxy:
        eb = expand_box(b, w, h, margin=margin, min_pad=min_pad)
        draw.rectangle([float(x) for x in eb], fill=255)
    draw.rectangle([float(x) for x in cand_xyxy], fill=0)
    arr = np.asarray(mask, dtype=np.uint8)
    return Image.composite(blurred_full, img, mask), float((arr > 0).mean())


def mask_matched_area_distractor(
    img: Image.Image,
    blurred_full: Image.Image,
    distractor_xyxy: Sequence[float],
    target_area_px: float,
    cand_xyxy: Sequence[float],
    gt_boxes_xyxy: Sequence[Sequence[float]],
    margin: float = 0.10,
    min_pad: float = 12.0,
) -> Tuple[Image.Image, float]:
    w, h = img.size
    dx1, dy1, dx2, dy2 = [float(v) for v in distractor_xyxy]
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
    for g in gt_boxes_xyxy:
        eg = expand_box(g, w, h, margin=margin, min_pad=min_pad)
        draw.rectangle([float(x) for x in eg], fill=0)
    arr = np.asarray(mask, dtype=np.uint8)
    return Image.composite(blurred_full, img, mask), float((arr > 0).mean())


def pick_real_object_distractor(
    cand_box: Sequence[float],
    gt_boxes_xyxy: Sequence[Sequence[float]],
    object_boxes_xyxy: Sequence[Sequence[float]],
    target_area_ratio: float,
    w: int,
    h: int,
) -> Optional[List[float]]:
    best: Optional[List[float]] = None
    best_diff = float("inf")
    for b in object_boxes_xyxy:
        if iou(b, cand_box) > 1e-6:
            continue
        if any(iou(b, g) > 1e-6 for g in gt_boxes_xyxy):
            continue
        diff = abs(box_area_ratio(b, w, h) - target_area_ratio)
        if diff < best_diff:
            best_diff = diff
            best = [float(x) for x in b]
    return best


def build_counterfactual_views(
    img: Image.Image,
    cand_box: Sequence[float],
    gt_boxes_xyxy: Sequence[Sequence[float]],
    distractor_box: Sequence[float],
    global_max_pixels: int = 524288,
    crop_max_pixels: int = 262144,
    crop_min_pixels: int = 50176,
    blur_radius_frac: float = 0.025,
    blur_radius_min: float = 12.0,
    precomputed_blurred: Optional[Image.Image] = None,
) -> Dict[str, Any]:
    w, h = img.size
    blurred = (
        precomputed_blurred
        if precomputed_blurred is not None
        else _blur_image(img, radius_frac=blur_radius_frac, min_radius=blur_radius_min)
    )
    gt_img, gt_ratio = mask_boxes_outside_cand(img, blurred, gt_boxes_xyxy, cand_box)
    target_area_px = gt_ratio * float(w * h)
    dist_img, dist_ratio = mask_matched_area_distractor(
        img, blurred, distractor_box, target_area_px, cand_box, gt_boxes_xyxy
    )
    crop = fit_budget(crop_safe(img, cand_box), crop_max_pixels, crop_min_pixels)
    return {
        "crop": crop,
        "global_orig": fit_budget(draw_red_box(img, cand_box), global_max_pixels),
        "global_gt": fit_budget(draw_red_box(gt_img, cand_box), global_max_pixels),
        "global_dist": fit_budget(draw_red_box(dist_img, cand_box), global_max_pixels),
        "gt_mask_ratio": gt_ratio,
        "dist_mask_ratio": dist_ratio,
    }
