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
    import gc
    import pyarrow.parquet as pq

    assert res in ("4k", "8k"), f"Unsupported HR-Bench resolution: {res}"
    img_dir = Path(data_dir) / "hr_imgs" / res
    img_dir.mkdir(parents=True, exist_ok=True)
    meta_path = img_dir / "meta.json"

    if not meta_path.exists():
        hr_dir = download_hrbench(data_dir, res=res) if auto_download else Path(data_dir) / "hr_bench"
        pq_path = hr_dir / f"hr_bench_{res}.parquet"
        meta_cols = ["cycle_category", "category", "question", "A", "B", "C", "D", "answer"]
        df = pd.read_parquet(pq_path, columns=meta_cols)
        df["qid"] = (df["cycle_category"] == 0).cumsum() - 1
        all_qids_meta = sorted(int(q) for q in df["qid"].unique().tolist())

        # Stream image column only if any JPEG is missing to avoid multi-GB RAM spikes on 8K
        if not all((img_dir / f"{q:03d}.jpg").exists() for q in all_qids_meta):
            pf = pq.ParquetFile(pq_path)
            cur_qid = -1
            for batch in pf.iter_batches(batch_size=8, columns=["cycle_category", "image"]):
                cycs = batch.column("cycle_category").to_pylist()
                imgs = batch.column("image").to_pylist()
                for cyc_val, b64_img in zip(cycs, imgs):
                    if int(cyc_val) == 0:
                        cur_qid += 1
                    p = img_dir / f"{cur_qid:03d}.jpg"
                    if not p.exists():
                        with open(p, "wb") as f:
                            f.write(base64.b64decode(b64_img))
            del pf

        records = []
        for qid, grp in df.groupby("qid", sort=True):
            for _, row in grp.iterrows():
                opts = [str(row["A"]), str(row["B"]), str(row["C"]), str(row["D"])]
                gt = str(row["answer"]).strip().upper()
                records.append(
                    {
                        "qid": int(qid),
                        "cycle": int(row["cycle_category"]),
                        "category": str(row["category"]),
                        "question": str(row["question"]),
                        "options": opts,
                        "gt": gt,
                    }
                )
        meta_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        del df
        gc.collect()

    records = json.loads(meta_path.read_text(encoding="utf-8"))
    all_qids = sorted({int(r["qid"]) for r in records})
    if max_questions is not None and max_questions < len(all_qids):
        all_qids = sorted(random.Random(seed).sample(all_qids, max_questions))
    qid_set = set(all_qids)
    cycle_set = set(cycles)

    items: List[Dict[str, Any]] = []
    for r in records:
        qid = int(r["qid"])
        cyc = int(r["cycle"])
        if qid not in qid_set or cyc not in cycle_set:
            continue
        opts = r["options"]
        gt = r["gt"]
        items.append(
            {
                "id": f"{res}/{qid:03d}/c{cyc}",
                "qid": qid,
                "cycle": cyc,
                "benchmark": f"hr_{res}",
                "task_type": "mcq",
                "category": r["category"],
                "image": str(img_dir / f"{qid:03d}.jpg"),
                "question": r["question"],
                "options": opts,
                "gt": gt,
                "gt_text": opts["ABCD".index(gt)] if gt in "ABCD" else "",
                "bbox": None,
                "target_object": None,
            }
        )
    return items


def load_mme_realworld_lite(
    data_dir: str | Path,
    prereg_ids_path: str | Path,
    revision: str = "0e378f64aea87bb2c30dae8bc600f99fae966711",
) -> List[Dict[str, Any]]:
    import re
    import tempfile
    import zipfile
    from huggingface_hub import hf_hub_download

    prereg = json.loads(Path(prereg_ids_path).read_text(encoding="utf-8"))
    selected_indices = set(int(i) for i in prereg["selected_indices"])
    target_dir = Path(data_dir) / "mme_realworld_lite"
    img_dir = target_dir / "imgs"
    meta_path = target_dir / "MME-RealWorld-Lite.json"
    img_dir.mkdir(parents=True, exist_ok=True)

    need_extract = not meta_path.exists()
    if not need_extract:
        records_chk = json.loads(meta_path.read_text(encoding="utf-8"))
        for idx in selected_indices:
            bname = Path(str(records_chk[idx]["Image"])).name
            if not (img_dir / bname).exists():
                need_extract = True
                break

    if need_extract:
        tmp_dir = Path(tempfile.gettempdir()) / "mme_lite_dl"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        zip_path = hf_hub_download(
            repo_id="yifanzhang114/MME-RealWorld-Lite",
            filename="data.zip",
            repo_type="dataset",
            revision=revision,
            local_dir=str(tmp_dir),
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            by_base = {Path(n).name: n for n in names if not n.endswith("/")}
            json_member = prereg.get("zip_json_entry", "data/MME-RealWorld-Lite.json")
            if json_member not in names:
                json_member = [n for n in names if n.lower().endswith(".json")][0]
            raw_json = zf.read(json_member)
            meta_path.write_bytes(raw_json)
            records_all = json.loads(raw_json.decode("utf-8"))
            needed_imgs = {Path(str(records_all[idx]["Image"])).name for idx in selected_indices}
            for bname in needed_imgs:
                dst = img_dir / bname
                if not dst.exists():
                    member = f"data/imgs/{bname}"
                    if member not in names:
                        member = by_base[bname]
                    dst.write_bytes(zf.read(member))
        try:
            Path(zip_path).unlink(missing_ok=True)
        except OSError:
            pass

    records = json.loads(meta_path.read_text(encoding="utf-8"))
    items: List[Dict[str, Any]] = []
    for idx in sorted(selected_indices):
        r = records[idx]
        bname = Path(str(r["Image"])).name
        raw_choices = r["Answer choices"]
        opts = [re.sub(r"^\([A-F]\)\s*", "", str(c).strip()) for c in raw_choices]
        gt = str(r["Ground truth"]).strip().upper()
        if gt.startswith("(") and gt.endswith(")"):
            gt = gt[1:-1].strip()
        items.append(
            {
                "id": f"mme_lite/{idx}",
                "idx": idx,
                "qid": str(r.get("Question_id", idx)),
                "image_id": bname,
                "cycle": 0,
                "benchmark": "mme_realworld_lite",
                "task_type": "mcq",
                "subtask": str(r.get("Subtask", "")),
                "category": str(r.get("Category", "")),
                "image": str(img_dir / bname),
                "question": str(r["Text"]).strip(),
                "options": opts,
                "gt": gt,
                "gt_text": opts["ABCDEF".index(gt)] if gt in "ABCDEF" and "ABCDEF".index(gt) < len(opts) else "",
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
