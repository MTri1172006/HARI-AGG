"""Dataset loaders for V*Bench, HR-Bench (4K/8K, 4 cycles), and Visual CoT (strict train/test)."""

from __future__ import annotations

import base64
import glob
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

IMG_EXTS = (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG", ".webp")


def _find_image(folder: str | Path, stem: str) -> Optional[str]:
    for ext in IMG_EXTS:
        p = os.path.join(str(folder), stem + ext)
        if os.path.exists(p):
            return p
    return None


def download_vstar(data_dir: str | Path) -> Path:
    from huggingface_hub import snapshot_download

    target = Path(data_dir) / "vstar_bench"
    if not (target / "direct_attributes").exists():
        snapshot_download("craigwu/vstar_bench", repo_type="dataset", local_dir=str(target))
    return target


def download_hrbench(data_dir: str | Path, res: str = "4k") -> Path:
    from huggingface_hub import snapshot_download

    target = Path(data_dir) / "hr_bench"
    pq = f"hr_bench_{res}.parquet"
    if not (target / pq).exists():
        snapshot_download(
            "DreamMr/HR-Bench",
            repo_type="dataset",
            local_dir=str(target),
            allow_patterns=[pq],
        )
    return target


def load_vstar(
    data_dir: str | Path,
    seed: int = 0,
    categories: Sequence[str] = ("direct_attributes", "relative_position"),
    max_samples: Optional[int] = None,
    auto_download: bool = True,
) -> List[Dict[str, Any]]:
    """Load V*Bench (default 191 samples: 115 direct_attributes + 76 relative_position).

    Preserves the exact deterministic option shuffling from hari-test.ipynb (SEED=0),
    where raw `options[0]` is ground truth before shuffling.
    """
    vstar_dir = download_vstar(data_dir) if auto_download else Path(data_dir) / "vstar_bench"
    samples: List[Dict[str, Any]] = []
    for cat in categories:
        folder = vstar_dir / cat
        for jp in sorted(glob.glob(str(folder / "*.json"))):
            stem = Path(jp).stem
            ip = _find_image(folder, stem)
            if ip is None:
                continue
            with open(jp, "r", encoding="utf-8") as f:
                ann = json.load(f)
            opts = ann["options"]
            rng = random.Random(f"{seed}-{cat}-{stem}")
            order = list(range(len(opts)))
            rng.shuffle(order)
            shuffled = [opts[i] for i in order]
            gt_letter = "ABCD"[order.index(0)]
            samples.append(
                {
                    "id": f"{cat}/{stem}",
                    "qid": f"{cat}/{stem}",
                    "cycle": 0,
                    "benchmark": "vstar",
                    "task_type": "mcq",
                    "category": cat,
                    "image": ip,
                    "question": ann["question"],
                    "options": shuffled,
                    "gt": gt_letter,
                    "gt_text": opts[0],
                    "bbox": ann.get("bbox"),  # list of [x, y, w, h]
                    "target_object": ann.get("target_object"),
                }
            )
    if max_samples is not None and max_samples < len(samples):
        samples = sorted(
            random.Random(seed).sample(samples, max_samples),
            key=lambda s: s["id"],
        )
    return samples


def load_hrbench(
    data_dir: str | Path,
    res: str = "4k",
    cycles: Sequence[int] = (0, 1, 2, 3),
    max_questions: Optional[int] = None,
    seed: int = 0,
    auto_download: bool = True,
) -> List[Dict[str, Any]]:
    """Load HR-Bench 4K or 8K (200 questions x up to 4 cyclic permutations = 800 rows)."""
    assert res in ("4k", "8k"), f"Unsupported HR-Bench resolution: {res}"
    hr_dir = download_hrbench(data_dir, res=res) if auto_download else Path(data_dir) / "hr_bench"
    pq_path = hr_dir / f"hr_bench_{res}.parquet"
    img_dir = Path(data_dir) / "hr_imgs" / res
    img_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(pq_path)
    df["qid"] = (df["cycle_category"] == 0).cumsum() - 1

    all_qids = sorted(df["qid"].unique().tolist())
    if max_questions is not None and max_questions < len(all_qids):
        all_qids = sorted(random.Random(seed).sample(all_qids, max_questions))
    qid_set = set(all_qids)
    cycle_set = set(cycles)

    items: List[Dict[str, Any]] = []
    for qid, grp in df.groupby("qid", sort=True):
        if int(qid) not in qid_set:
            continue
        img_path = img_dir / f"{int(qid):03d}.jpg"
        if not img_path.exists():
            with open(img_path, "wb") as f:
                f.write(base64.b64decode(grp["image"].iloc[0]))
        for _, row in grp.iterrows():
            cyc = int(row["cycle_category"])
            if cyc not in cycle_set:
                continue
            opts = [str(row["A"]), str(row["B"]), str(row["C"]), str(row["D"])]
            gt = str(row["answer"]).strip().upper()
            items.append(
                {
                    "id": f"{res}/{int(qid):03d}/c{cyc}",
                    "qid": int(qid),
                    "cycle": cyc,
                    "benchmark": f"hr_{res}",
                    "task_type": "mcq",
                    "category": str(row["category"]),  # "single" or "cross"
                    "image": str(img_path),
                    "question": str(row["question"]),
                    "options": opts,
                    "gt": gt,
                    "gt_text": opts["ABCD".index(gt)] if gt in "ABCD" else "",
                    "bbox": None,
                    "target_object": None,
                }
            )
    return items


def load_viscot_split(
    viscot_json: str | Path,
    image_root: str | Path,
    split_name: str = "train",
    domains: Optional[Sequence[str]] = None,
    max_samples: Optional[int] = 1000,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Load Visual CoT JSON annotations (`deepcs233/Visual-CoT`) with strict train/test separation.

    Supports standard Visual CoT JSON records containing `image`, `conversations` (or `question`/`answer`),
    `bbox` (normalized or pixel xyxy), and `dataset` / `domain`.
    """
    with open(viscot_json, "r", encoding="utf-8") as f:
        raw = json.load(f)

    domain_set = {d.lower() for d in domains} if domains else None
    samples: List[Dict[str, Any]] = []

    for idx, r in enumerate(raw):
        ds = str(r.get("dataset", r.get("domain", "unknown")))
        if domain_set and ds.lower() not in domain_set:
            continue

        img_rel = r.get("image")
        if isinstance(img_rel, list):
            img_rel = img_rel[0]
        if not img_rel:
            continue
        img_path = Path(image_root) / str(img_rel)
        if not img_path.exists():
            continue

        question = r.get("question")
        answer = r.get("answer")
        bbox_xyxy = r.get("bbox")

        # Parse LLaVA-style Visual CoT conversations if explicit fields are absent
        if (question is None or answer is None) and "conversations" in r:
            convs = r["conversations"]
            if len(convs) >= 2:
                q_raw = convs[0].get("value", "")
                question = (
                    q_raw.replace("<image>", "")
                    .replace(
                        "Please provide the bounding box coordinate of the region that can help you answer the question better.",
                        "",
                    )
                    .strip()
                )
                # Final GPT turn holds the answer
                answer = convs[-1].get("value", "").strip()
                if bbox_xyxy is None and len(convs) >= 4:
                    import re

                    m = re.search(
                        r"\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]",
                        convs[1].get("value", ""),
                    )
                    if m:
                        bbox_xyxy = [float(m.group(i)) for i in range(1, 5)]

        if not question or answer is None:
            continue

        samples.append(
            {
                "id": f"viscot_{split_name}/{ds}/{r.get('question_id', idx)}",
                "qid": f"{ds}/{r.get('question_id', idx)}",
                "cycle": 0,
                "benchmark": f"viscot_{split_name}",
                "task_type": "open",
                "category": ds,
                "image": str(img_path),
                "question": str(question),
                "options": None,
                "gt": str(answer),
                "gt_text": str(answer),
                "bbox_xyxy": bbox_xyxy,  # normalized [0..1] or pixel xyxy; resolved when image opens
                "bbox": None,
                "target_object": None,
            }
        )

    if max_samples is not None and max_samples < len(samples):
        samples = sorted(
            random.Random(seed).sample(samples, max_samples),
            key=lambda s: s["id"],
        )
    return samples
