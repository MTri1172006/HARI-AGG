from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cmi_data import (
    assert_disjoint_splits,
    filter_disjoint_train_records,
    is_superlative_or_ordinal,
    pick_real_object_distractor,
)
from src.cmi_loss import write_checksums
from src.utils import append_jsonl, box_area_ratio, ensure_dir, iou, read_jsonl

COCO_INSTANCES_HF_URL = (
    "https://huggingface.co/datasets/openflamingo/eval_benchmark/resolve/"
    "287b8dbaea1d27cdd8007060c184a37e7ecdeb73/mscoco_karpathy/annotations/instances_train2014.json"
)
COCO_ANNOT_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"


def _download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    ensure_dir(dest.parent)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def ensure_coco_instances(data_dir: Path) -> Path:
    ann_path = data_dir / "coco" / "instances_train2014.json"
    if ann_path.exists() and ann_path.stat().st_size > 1_000_000:
        return ann_path
    ensure_dir(ann_path.parent)
    try:
        return _download_file(COCO_INSTANCES_HF_URL, ann_path)
    except Exception:
        zip_path = data_dir / "coco" / "annotations_trainval2014.zip"
        _download_file(COCO_ANNOT_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open("annotations/instances_train2014.json") as src, open(ann_path, "wb") as dst:
                dst.write(src.read())
        return ann_path


def load_coco_boxes_by_image(instances_path: Path) -> Tuple[Dict[int, Tuple[int, int, str]], Dict[int, List[Tuple[int, List[float]]]]]:
    raw = json.loads(instances_path.read_text(encoding="utf-8"))
    img_info: Dict[int, Tuple[int, int, str]] = {}
    for im in raw["images"]:
        img_info[int(im["id"])] = (int(im["width"]), int(im["height"]), str(im["file_name"]))

    by_img: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)
    for ann in raw["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 2.0 or h <= 2.0:
            continue
        by_img[int(ann["image_id"])].append((int(ann["category_id"]), [x, y, x + w, y + h]))
    return img_info, by_img


def _extract_expr(row: Dict[str, Any]) -> str:
    for key in ("raw", "caption", "sentence", "question", "expr"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    sents = row.get("sentences")
    if isinstance(sents, list) and sents:
        first = sents[0]
        if isinstance(first, dict):
            return str(first.get("raw") or first.get("sent") or "").strip()
        if isinstance(first, str):
            return first.strip()
    return ""


def _extract_image_id(row: Dict[str, Any]) -> Optional[int]:
    if row.get("image_id") is not None:
        try:
            return int(row["image_id"])
        except Exception:
            pass
    fn = str(row.get("file_name") or "")
    digits = "".join(ch for ch in fn.rsplit("_", 1)[-1] if ch.isdigit())
    return int(digits) if digits else None


def _to_xyxy(bbox: Sequence[float]) -> List[float]:
    x, y, a, b = [float(v) for v in bbox[:4]]
    return [x, y, x + a, y + b]


def _match_coco_gt(
    gt_xyxy: Sequence[float],
    cat_id: Optional[int],
    coco_objs: Sequence[Tuple[int, List[float]]],
) -> Tuple[Optional[int], List[List[float]], List[List[float]]]:
    best_cat = cat_id
    if best_cat is None:
        best_iou = 0.0
        for cid, box in coco_objs:
            ov = iou(gt_xyxy, box)
            if ov > best_iou:
                best_iou = ov
                best_cat = cid
    same_cls_negs: List[List[float]] = []
    all_objs: List[List[float]] = []
    for cid, box in coco_objs:
        all_objs.append(box)
        if iou(box, gt_xyxy) > 1e-6:
            continue
        if best_cat is not None and cid == best_cat:
            same_cls_negs.append(box)
    return best_cat, same_cls_negs, all_objs


def _download_coco_images(file_names: Sequence[str], img_dir: Path, max_workers: int = 16) -> Set[str]:
    ensure_dir(img_dir)
    missing = [fn for fn in sorted(set(file_names)) if not (img_dir / fn).exists()]

    def _fetch(fn: str) -> Optional[str]:
        dest = img_dir / fn
        split = "val2014" if "val2014" in fn else "train2014"
        url = f"http://images.cocodataset.org/{split}/{fn}"
        try:
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
            return fn
        except Exception:
            return None

    if missing:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            list(tqdm(ex.map(_fetch, missing), total=len(missing), desc="DownloadCOCO"))
    return {fn for fn in file_names if (img_dir / fn).exists() and (img_dir / fn).stat().st_size > 1000}


def build_refcoco_pools(
    ds_name: str,
    split: str,
    img_info: Dict[int, Tuple[int, int, str]],
    coco_by_img: Dict[int, List[Tuple[int, List[float]]]],
    img_dir: Path,
    max_neg_per_pool: int = 3,
) -> Tuple[List[Dict[str, Any]], Set[int]]:
    from datasets import load_dataset

    ds_dict = load_dataset(ds_name)
    avail = list(ds_dict.keys())
    if split in ds_dict:
        ds = ds_dict[split]
    elif split == "validation" and "val" in ds_dict:
        ds = ds_dict["val"]
    elif split == "test" and "testA" in ds_dict:
        from datasets import concatenate_datasets

        parts = [ds_dict[k] for k in ("testA", "testB") if k in ds_dict]
        ds = concatenate_datasets(parts)
    else:
        raise KeyError(f"Split {split} not found in {ds_name} (available: {avail})")
    all_img_ids: Set[int] = set()
    pools: List[Dict[str, Any]] = []

    for idx, row in enumerate(ds):
        img_id = _extract_image_id(row)
        if img_id is None:
            continue
        all_img_ids.add(img_id)
        if img_id not in img_info:
            continue
        expr = _extract_expr(row)
        bbox = row.get("bbox")
        if not expr or not bbox or len(bbox) < 4:
            continue

        w, h, fn = img_info[img_id]
        gt_xyxy = _to_xyxy(bbox)
        cat_raw = row.get("category_id")
        cat_id = int(cat_raw) if cat_raw is not None else None
        _, same_cls_negs, all_objs = _match_coco_gt(gt_xyxy, cat_id, coco_by_img.get(img_id, []))
        if not same_cls_negs:
            continue

        gt_ratio = box_area_ratio(gt_xyxy, w, h)
        # Keep only pools where at least one neg has a valid disjoint real-object distractor.
        valid_negs: List[Tuple[List[float], List[float]]] = []
        for nb in same_cls_negs:
            db = pick_real_object_distractor(nb, [gt_xyxy], all_objs, gt_ratio, w, h)
            if db is not None:
                valid_negs.append((nb, db))
            if len(valid_negs) >= max_neg_per_pool:
                break
        if not valid_negs:
            continue

        pools.append(
            {
                "id": f"{ds_name.split('/')[-1]}_{split}_{idx}",
                "image_id": str(img_id),
                "file_name": fn,
                "image": str(img_dir / fn),
                "expr": expr,
                "is_superlative": is_superlative_or_ordinal(expr),
                "gt_box": [round(v, 2) for v in gt_xyxy],
                "gt_boxes": [[round(v, 2) for v in gt_xyxy]],
                "neg_boxes": [[round(v, 2) for v in nb] for nb, _ in valid_negs],
                "all_object_boxes": [[round(v, 2) for v in b] for b in all_objs],
                "candidates": (
                    [{"box": [round(v, 2) for v in gt_xyxy], "is_pos": True, "distractor_box": None}]
                    + [
                        {
                            "box": [round(v, 2) for v in nb],
                            "is_pos": False,
                            "distractor_box": [round(v, 2) for v in db],
                        }
                        for nb, db in valid_negs
                    ]
                ),
            }
        )
    return pools, all_img_ids


def build_refl4_eval(
    data_dir: Path,
    max_eval: int = 300,
    seed: int = 0,
) -> Tuple[List[Dict[str, Any]], Set[int]]:
    import tarfile
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    img_dir = ensure_dir(data_dir / "refl4_images")
    ds_dict = load_dataset("JierunChen/Ref-L4")
    split_name = "val" if "val" in ds_dict else ("validation" if "validation" in ds_dict else list(ds_dict.keys())[0])
    ds = ds_dict[split_name]

    extracted_dir: Optional[Path] = None
    first_item = ds[0] if len(ds) > 0 else {}
    if not isinstance(first_item.get("image"), Image.Image):
        tar_path = Path(hf_hub_download("JierunChen/Ref-L4", filename="images.tar.gz", repo_type="dataset"))
        extracted_dir = ensure_dir(data_dir / "refl4_extracted")
        marker = extracted_dir / ".extracted"
        if not marker.exists():
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(extracted_dir)
            marker.write_text("ok", encoding="utf-8")

    file_index: Dict[str, Path] = {}
    if extracted_dir is not None:
        for p in extracted_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                file_index[p.name] = p

    coco_ids: Set[int] = set()
    by_img: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for idx, row in enumerate(ds):
        src = str(row.get("source") or row.get("dataset") or "").lower()
        fn = str(row.get("file_name") or row.get("image_name") or row.get("image_path") or "")
        raw_img_id = row.get("image_id") or row.get("img_id") or fn or f"refl4_{idx}"
        if "coco" in src or "coco" in fn.lower():
            cid = _extract_image_id(row)
            if cid is not None:
                coco_ids.add(cid)
            continue
        by_img[str(raw_img_id)].append({"idx": idx, "row": row, "fn": Path(fn).name if fn else ""})

    rng = random.Random(seed)
    multi_imgs = [k for k, v in by_img.items() if len(v) >= 2]
    rng.shuffle(multi_imgs)

    eval_records: List[Dict[str, Any]] = []
    for img_key in multi_imgs:
        if len(eval_records) >= max_eval:
            break
        group = by_img[img_key]
        first_row = group[0]["row"]
        pil_img = first_row.get("image")
        if isinstance(pil_img, Image.Image):
            safe_name = f"o365_{''.join(ch if ch.isalnum() else '_' for ch in img_key)}.jpg"
            img_path = img_dir / safe_name
            if not img_path.exists():
                pil_img.convert("RGB").save(img_path, format="JPEG", quality=92)
            w, h = pil_img.size
        else:
            fn_base = group[0]["fn"]
            found = file_index.get(fn_base) or file_index.get(f"{img_key}.jpg")
            if found is None or not found.exists():
                continue
            img_path = found
            with Image.open(img_path) as im:
                w, h = im.size

        boxes_and_rows: List[Tuple[List[float], str, Any]] = []
        for item in group:
            r = item["row"]
            bb = r.get("bbox")
            expr = _extract_expr(r)
            if not bb or len(bb) < 4 or not expr:
                continue
            xyxy = _to_xyxy(bb)
            if xyxy[2] <= xyxy[0] + 2 or xyxy[3] <= xyxy[1] + 2:
                continue
            boxes_and_rows.append((xyxy, expr, r.get("category_id")))

        if len(boxes_and_rows) < 2:
            continue

        all_boxes = [b for b, _, _ in boxes_and_rows]
        per_img_kept = 0
        for q_i, (gt_b, expr, cat_id) in enumerate(boxes_and_rows):
            if len(eval_records) >= max_eval or per_img_kept >= 2:
                break
            negs = [b for b, _, c in boxes_and_rows if iou(b, gt_b) <= 1e-6 and (cat_id is None or c == cat_id)]
            if not negs:
                negs = [b for b, _, _ in boxes_and_rows if iou(b, gt_b) <= 1e-6]
            if not negs:
                continue
            gt_ratio = box_area_ratio(gt_b, w, h)
            cands = [{"box": [round(v, 2) for v in gt_b], "is_pos": True, "distractor_box": None}]
            for nb in negs[:3]:
                db = pick_real_object_distractor(nb, [gt_b], all_boxes, gt_ratio, w, h)
                cands.append(
                    {
                        "box": [round(v, 2) for v in nb],
                        "is_pos": False,
                        "distractor_box": [round(v, 2) for v in db] if db is not None else None,
                    }
                )
            per_img_kept += 1
            eval_records.append(
                {
                    "id": f"refl4_o365_{img_key}_{q_i}",
                    "image_id": f"o365_{img_key}",
                    "image": str(img_path),
                    "expr": expr,
                    "is_superlative": is_superlative_or_ordinal(expr),
                    "gt_box": [round(v, 2) for v in gt_b],
                    "gt_boxes": [[round(v, 2) for v in gt_b]],
                    "candidates": cands,
                }
            )
    return eval_records, coco_ids


def build_vstar_cmi_eval(step_a_manifest: Path, out_path: Path) -> int:
    rows = read_jsonl(step_a_manifest)
    if out_path.exists():
        out_path.unlink()
    kept = 0
    for r in rows:
        cands = r.get("candidates") or []
        if not cands:
            continue
        phrases = list(dict.fromkeys(str(c["phrase"]).strip() for c in cands if c.get("phrase")))
        expr = phrases[0] if len(phrases) == 1 else (", ".join(phrases) if phrases else r["question"])
        rec = {
            "id": r["id"],
            "image_id": str(r["image_id"]),
            "image": r["image"],
            "expr": expr,
            "question": r["question"],
            "is_superlative": is_superlative_or_ordinal(expr) or is_superlative_or_ordinal(r["question"]),
            "gt_boxes": r["gt_boxes"],
            "candidates": cands,
        }
        append_jsonl(out_path, rec)
        kept += 1
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="results/phase2_cmi/manifests")
    ap.add_argument("--step_a_manifest", type=str, default="results/step_a_explicit_exclusion/vstar_323pos_609neg_manifest.jsonl")
    ap.add_argument("--max_train_pools", type=int, default=2400)
    ap.add_argument("--max_eval_refcocoplus", type=int, default=300)
    ap.add_argument("--max_eval_refl4", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = ensure_dir(Path(args.out_dir))
    coco_img_dir = ensure_dir(data_dir / "coco" / "images")

    instances_path = ensure_coco_instances(data_dir)
    img_info, coco_by_img = load_coco_boxes_by_image(instances_path)

    train_pools, _ = build_refcoco_pools("jxu124/refcocog", "train", img_info, coco_by_img, coco_img_dir)
    refcocog_val_pools, refcocog_val_ids = build_refcoco_pools("jxu124/refcocog", "validation", img_info, coco_by_img, coco_img_dir)
    _, refcocog_test_ids = build_refcoco_pools("jxu124/refcocog", "test", img_info, coco_by_img, coco_img_dir)
    refcocoplus_val_pools, refcocoplus_val_ids = build_refcoco_pools("jxu124/refcocoplus", "validation", img_info, coco_by_img, coco_img_dir)
    _, refcocoplus_test_ids = build_refcoco_pools("jxu124/refcocoplus", "test", img_info, coco_by_img, coco_img_dir)

    refl4_records: List[Dict[str, Any]] = []
    refl4_coco_ids: Set[int] = set()
    try:
        refl4_records, refl4_coco_ids = build_refl4_eval(data_dir, max_eval=args.max_eval_refl4, seed=args.seed)
    except Exception as exc:
        print(f"[WARN] Ref-L4 load skipped/fallback: {exc}")

    # Strict COCO image_id deduplication across every eval split.
    forbidden_ids = refcocog_val_ids | refcocog_test_ids | refcocoplus_val_ids | refcocoplus_test_ids | refl4_coco_ids
    train_disjoint, n_removed = filter_disjoint_train_records(train_pools, forbidden_ids)

    rng = random.Random(args.seed)
    rng.shuffle(train_disjoint)
    train_selected = train_disjoint[: args.max_train_pools]

    rng.shuffle(refcocoplus_val_pools)
    eval_rcp = refcocoplus_val_pools[: args.max_eval_refcocoplus]

    needed_fns = [r["file_name"] for r in train_selected] + [r["file_name"] for r in eval_rcp]
    avail_fns = _download_coco_images(needed_fns, coco_img_dir)
    train_selected = [r for r in train_selected if r["file_name"] in avail_fns]
    eval_rcp = [r for r in eval_rcp if r["file_name"] in avail_fns]

    assert_disjoint_splits(train_selected, [eval_rcp, refcocog_val_pools, refl4_records])

    written: List[str] = []
    for fname, recs in [
        ("train_disjoint.jsonl", train_selected),
        ("eval_refcocoplus_mi.jsonl", eval_rcp),
        ("eval_refl4_o365.jsonl", refl4_records),
    ]:
        p = out_dir / fname
        if p.exists():
            p.unlink()
        for r in recs:
            append_jsonl(p, r)
        written.append(fname)

    n_vstar = 0
    step_a_p = Path(args.step_a_manifest)
    if step_a_p.exists():
        n_vstar = build_vstar_cmi_eval(step_a_p, out_dir / "eval_vstar_323_609.jsonl")
        written.append("eval_vstar_323_609.jsonl")

    summary = {
        "train_pools_raw": len(train_pools),
        "removed_overlap_pools": n_removed,
        "forbidden_eval_coco_ids": len(forbidden_ids),
        "train_disjoint_kept": len(train_selected),
        "train_superlative_frac": round(
            sum(int(r["is_superlative"]) for r in train_selected) / max(1, len(train_selected)), 4
        ),
        "eval_refcocoplus_mi": len(eval_rcp),
        "eval_refl4_o365": len(refl4_records),
        "eval_vstar_images": n_vstar,
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    written.append("build_summary.json")
    write_checksums(out_dir, written)
    print("CMI_DATASETS_READY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
