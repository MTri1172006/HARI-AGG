"""Batched Full-Pool Multi-Box Grounding (HARI-AAG) and Legacy HARI v2 Grounding."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from .models import FlorenceGrounderModel
from .utils import box_area_ratio, expand_box, nms_boxes


def build_overlapping_tiles(
    img: Image.Image,
    k: int = 2,
    overlap: float = 0.15,
) -> List[Tuple[str, Image.Image, float, float]]:
    """Split `img` into k x k overlapping tiles, returning (tag, tile_img, x_offset, y_offset)."""
    w, h = img.size
    tw, th = w / k, h / k
    tiles: List[Tuple[str, Image.Image, float, float]] = []
    for i in range(k):
        for j in range(k):
            x1 = max(0.0, (j - overlap) * tw)
            y1 = max(0.0, (i - overlap) * th)
            x2 = min(float(w), (j + 1 + overlap) * tw)
            y2 = min(float(h), (i + 1 + overlap) * th)
            tile = img.crop((int(x1), int(y1), int(x2), int(y2)))
            tiles.append((f"t{i}{j}", tile, x1, y1))
    return tiles


def ground_full_pool(
    grounder: FlorenceGrounderModel,
    img: Image.Image,
    phrase: str,
    k: int = 2,
    overlap: float = 0.15,
    expand_margin: float = 0.10,
    min_pad_px: float = 24.0,
    max_area_ratio: float = 0.50,
    nms_iou_thresh: float = 0.70,
    max_pool: int = 8,
    batch_tiles: bool = True,
    keep_only_first_per_tile: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run Florence-2 on Global + k x k overlapping tiles, keeping ALL boxes (no [:1]) + NMS.

    Returns:
        pool: list of dicts {box, raw_box, area, src}
        stats: timing & call count metadata
    """
    t0 = time.perf_counter()
    w, h = img.size
    raw_cands: List[Dict[str, Any]] = []
    n_flo_forwards = 0

    # 1. Global pass
    g_boxes = grounder.ground_single(img, phrase)
    n_flo_forwards += 1
    if keep_only_first_per_tile:
        g_boxes = g_boxes[:1]
    for b in g_boxes:
        eb = expand_box(b, w, h, margin=expand_margin, min_pad=min_pad_px)
        area = box_area_ratio(eb, w, h)
        if area < max_area_ratio:
            raw_cands.append({"box": eb, "raw_box": b, "area": area, "src": "global"})

    # 2. Overlapping k x k tile pass (batched in 1 forward call when batch_tiles=True)
    tiles = build_overlapping_tiles(img, k=k, overlap=overlap)
    if batch_tiles:
        tile_imgs = [t[1] for t in tiles]
        tile_phrases = [phrase] * len(tiles)
        batch_boxes = grounder.ground_batch(tile_imgs, tile_phrases)
        n_flo_forwards += 1
    else:
        batch_boxes = [grounder.ground_single(t[1], phrase) for t in tiles]
        n_flo_forwards += len(tiles)

    for (tag, _, x_off, y_off), t_boxes in zip(tiles, batch_boxes):
        if keep_only_first_per_tile:
            t_boxes = t_boxes[:1]
        for b in t_boxes:
            mapped = [b[0] + x_off, b[1] + y_off, b[2] + x_off, b[3] + y_off]
            eb = expand_box(mapped, w, h, margin=expand_margin, min_pad=min_pad_px)
            area = box_area_ratio(eb, w, h)
            if area < max_area_ratio:
                raw_cands.append({"box": eb, "raw_box": mapped, "area": area, "src": tag})

    # 3. Greedy NMS deduplication (preferring tile boxes with finer precision? preserve global first
    # so global & tile duplicates collapse cleanly; verification scores all surviving candidates)
    pool = nms_boxes(raw_cands, iou_thresh=nms_iou_thresh, score_key=None, max_keep=max_pool)
    stats = {
        "n_raw": len(raw_cands),
        "n_pool": len(pool),
        "n_flo_forwards": n_flo_forwards,
        "t_ground": time.perf_counter() - t0,
    }
    return pool, stats
