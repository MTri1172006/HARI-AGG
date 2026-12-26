from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_session3_replication import draw_red_box, erase_gt_outside_cand, max_gt_iou
from scripts.run_session4_controls_and_hr4k import (
    _paired_cluster_fpr,
    erase_box_outside_cand_and_gt,
    gt_mask_area_px,
    pick_pool_distractor,
)
from src.datasets import load_vstar
from src.grounder import ground_full_pool
from src.models import FlorenceGrounderModel, QwenVLM, resolve_dtype
from src.pipeline import HARIAAGPipeline
from src.prompts import question_conditioned_verify_prompt, unary_verify_prompt
from src.utils import (
    append_jsonl,
    crop_safe,
    ensure_dir,
    expand_box,
    fit_budget,
    iou,
    load_config,
    read_jsonl,
    set_seed,
    xywh_to_xyxy,
)


class GenericVLMVerifier:
    def __init__(self, model_id: str, dtype: str = "float16", device: str = "cuda:0") -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.dtype = resolve_dtype(dtype)
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=self.dtype, device_map=device, trust_remote_code=True
            ).eval()
        except TypeError:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=self.dtype, device_map=device, trust_remote_code=True
            ).eval()

        tk = self.processor.tokenizer
        self.yes_ids = self._single_token_ids(tk, ("Yes", " Yes"))
        self.no_ids = self._single_token_ids(tk, ("No", " No"))
        assert self.yes_ids and self.no_ids, f"Missing single-token Yes/No IDs for {model_id}"

    @staticmethod
    def _single_token_ids(tk: Any, variants: Sequence[str]) -> List[int]:
        ids: List[int] = []
        for s in variants:
            enc = tk.encode(s, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(int(enc[0]))
        return ids

    def _build_inputs(self, parts: Sequence[Tuple[str, Any]]) -> Dict[str, torch.Tensor]:
        content_inline = []
        content_placeholder = []
        imgs: List[Image.Image] = []
        for kind, val in parts:
            if kind == "text":
                content_inline.append({"type": "text", "text": val})
                content_placeholder.append({"type": "text", "text": val})
            else:
                content_inline.append({"type": "image", "image": val})
                content_placeholder.append({"type": "image"})
                imgs.append(val)

        try:
            prompt = self.processor.apply_chat_template(
                [{"role": "user", "content": content_placeholder}],
                add_generation_prompt=True,
                tokenize=False,
            )
            inputs = self.processor(text=prompt, images=imgs, return_tensors="pt")
        except Exception:
            inputs = self.processor.apply_chat_template(
                [{"role": "user", "content": content_inline}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )

        out: Dict[str, torch.Tensor] = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                v = v.to(self.device)
                if v.is_floating_point():
                    v = v.to(self.dtype)
                out[k] = v
        return out

    @torch.no_grad()
    def next_token_logits(self, parts: Sequence[Tuple[str, Any]]) -> torch.Tensor:
        inputs = self._build_inputs(parts)
        return self.model(**inputs, use_cache=False).logits[0, -1].float()

    @torch.no_grad()
    def yes_no_margin_parts(self, parts: Sequence[Tuple[str, Any]]) -> Tuple[float, float]:
        logits = self.next_token_logits(parts)
        if not torch.isfinite(logits).all():
            return float("nan"), float("nan")
        ly = torch.logsumexp(logits[self.yes_ids], dim=0)
        ln = torch.logsumexp(logits[self.no_ids], dim=0)
        margin = float((ly - ln).item())
        p_yes = float(torch.sigmoid(torch.tensor(margin)).item())
        return margin, p_yes

    def yes_no_margin_single(self, image: Image.Image, prompt: str) -> Tuple[float, float]:
        return self.yes_no_margin_parts([("img", image), ("text", prompt)])

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_preflight_smoke(model_id: str, dtype: str, device: str) -> Dict[str, Any]:
    verifier = GenericVLMVerifier(model_id, dtype=dtype, device=device)
    tk = verifier.processor.tokenizer

    img_red = Image.new("RGB", (384, 384), color=(220, 20, 20))
    img_blue = Image.new("RGB", (384, 384), color=(20, 40, 220))
    p_red = "Is this image mostly red? Answer Yes or No."

    def inspect_probe(parts: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        logits = verifier.next_token_logits(parts)
        finite = bool(torch.isfinite(logits).all().item())
        if not finite:
            return {"finite": False, "margin": None, "yn_prob_mass": 0.0, "top5": []}
        probs = torch.softmax(logits, dim=-1)
        top_v, top_i = torch.topk(probs, 5)
        top5 = [(int(i), tk.decode([int(i)]), round(float(v), 4)) for v, i in zip(top_v, top_i)]
        ly = torch.logsumexp(logits[verifier.yes_ids], dim=0)
        ln = torch.logsumexp(logits[verifier.no_ids], dim=0)
        yn_mass = float(probs[verifier.yes_ids + verifier.no_ids].sum().item())
        return {
            "finite": True,
            "margin": round(float((ly - ln).item()), 4),
            "yn_prob_mass": round(yn_mass, 4),
            "top5": top5,
        }

    p1 = inspect_probe([("img", img_red), ("text", p_red)])
    p2 = inspect_probe([("img", img_blue), ("text", p_red)])
    p3 = inspect_probe(
        [
            ("text", "Full image (red box marks candidate region):"),
            ("img", img_blue),
            ("text", "Zoomed candidate region:"),
            ("img", img_red),
            ("text", p_red),
        ]
    )
    peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if torch.cuda.is_available() else 0.0
    passed = (
        p1["finite"]
        and p2["finite"]
        and p3["finite"]
        and p1["margin"] is not None
        and p2["margin"] is not None
        and p1["margin"] > 0.0
        and p2["margin"] < 0.0
        and p1["yn_prob_mass"] >= 0.50
        and p2["yn_prob_mass"] >= 0.50
    )
    out = {
        "model_id": model_id,
        "dtype": dtype,
        "yes_tokens": [(i, tk.decode([i])) for i in verifier.yes_ids],
        "no_tokens": [(i, tk.decode([i])) for i in verifier.no_ids],
        "probe_yes": p1,
        "probe_no": p2,
        "probe_dual_2img": p3,
        "peak_vram_gb": peak_gb,
        "smoke_passed": bool(passed),
    }
    verifier.unload()
    print("CROSS_FAMILY_SMOKE:", json.dumps(out, ensure_ascii=False))
    return out


def extract_frozen_boxes(cfg: Dict[str, Any], out_manifest: Path, device: str = "cuda:0") -> Dict[str, Any]:
    samples = load_vstar(cfg["paths"]["data_dir"], seed=int(cfg["seed"]))
    vlm = QwenVLM(cfg["models"]["vlm_id"], cfg["models"]["dtype"], device=device)
    grounder = FlorenceGrounderModel(
        cfg["models"]["grounder_id"],
        cfg["models"]["dtype"],
        device=device,
        num_beams=int(cfg["grounding"]["florence_num_beams"]),
        max_new_tokens=int(cfg["grounding"]["florence_max_new_tokens"]),
    )
    pipe = HARIAAGPipeline(vlm, grounder, cfg)
    gcfg = cfg["grounding"]

    records: List[Dict[str, Any]] = []
    n_neg, n_pos = 0, 0
    for s in tqdm(samples, desc="ExtractFrozenBoxes"):
        img = Image.open(s["image"]).convert("RGB")
        w, h = img.size
        gt_bboxes = s.get("bbox") or []
        if not gt_bboxes:
            continue
        phrases, _ = pipe.extract_targets(s["question"])
        pools: List[Tuple[str, List[Dict[str, Any]]]] = []
        all_boxes: List[List[float]] = []
        for ph in phrases:
            pool, _ = ground_full_pool(
                pipe.grounder,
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
                keep_only_first_per_tile=False,
            )
            pools.append((ph, pool))
            all_boxes.extend([c["box"] for c in pool])

        if len(all_boxes) < 3:
            extra_pool, _ = ground_full_pool(
                pipe.grounder,
                img,
                "object",
                k=2,
                overlap=0.15,
                expand_margin=0.05,
                min_pad_px=12.0,
                max_area_ratio=0.35,
                nms_iou_thresh=0.70,
                max_pool=8,
                batch_tiles=True,
                keep_only_first_per_tile=False,
            )
            all_boxes.extend([c["box"] for c in extra_pool])

        gt_px = gt_mask_area_px(gt_bboxes, w, h)
        gt_ratio = gt_px / max(1.0, float(w * h))

        negs: List[Dict[str, Any]] = []
        poss: List[Dict[str, Any]] = []
        for ph, pool in pools:
            for c in pool:
                b = [float(x) for x in c["box"]]
                giou = max_gt_iou(b, gt_bboxes)
                if giou >= 0.50:
                    poss.append({"phrase": ph, "box": b, "gt_iou": round(giou, 4)})
                    continue
                if giou > 1e-6:
                    continue
                if any(
                    iou(b, expand_box(xywh_to_xyxy(g), w, h, margin=0.0, min_pad=0.0)) > 1e-6
                    for g in gt_bboxes
                ):
                    continue
                dist_box = pick_pool_distractor(b, all_boxes, gt_bboxes, gt_ratio, w, h)
                if dist_box is None:
                    continue
                negs.append({"phrase": ph, "box": b, "dist_box": [float(x) for x in dist_box]})

        n_neg += len(negs)
        n_pos += len(poss)
        records.append(
            {
                "id": s["id"],
                "category": s["category"],
                "image": s["image"],
                "question": s["question"],
                "gt_bboxes": gt_bboxes,
                "gt_px": round(float(gt_px), 2),
                "gt_ratio": round(float(gt_ratio), 6),
                "neg_candidates": negs,
                "pos_candidates": poss,
            }
        )

    vlm.unload()
    grounder.unload()
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_samples": len(records),
        "n_neg_images": sum(1 for r in records if r["neg_candidates"]),
        "n_neg_boxes": n_neg,
        "n_pos_images": sum(1 for r in records if r["pos_candidates"]),
        "n_pos_boxes": n_pos,
        "records": records,
    }
    out_manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"FROZEN_BOXES_SAVED: {out_manifest} "
        f"(neg={n_neg} across {payload['n_neg_images']} imgs, pos={n_pos} across {payload['n_pos_images']} imgs)"
    )
    return payload


def worker_eval_model(
    model_id: str,
    cfg: Dict[str, Any],
    manifest_path: Path,
    out_dir: Path,
    shard_id: int,
    num_shards: int,
    device: str,
) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["records"]
    shard = [r for idx, r in enumerate(records) if idx % num_shards == shard_id]

    log_path = out_dir / f"eval_s{shard_id}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(log_path)}
    todo = [r for r in shard if r["id"] not in done_ids]

    verifier = GenericVLMVerifier(model_id, dtype=cfg["models"]["dtype"], device=device)
    b = cfg["budgets"]
    tok = int(b["tok_pixels"])
    p_low = int(b["global_low_tokens"]) * tok
    p_verify = int(b["verify_crop_tokens"]) * tok
    min_verify = int(b["min_verify_pixels"])

    for r in tqdm(todo, desc=f"CrossFam[{Path(model_id).name}][gpu{shard_id}]"):
        if not r["neg_candidates"] and not r["pos_candidates"]:
            append_jsonl(log_path, {"id": r["id"], "category": r["category"], "negs": [], "poss": []})
            continue

        img = Image.open(r["image"]).convert("RGB")
        w, h = img.size
        gt_bboxes = r["gt_bboxes"]
        gt_px = float(r["gt_px"])
        gt_ratio = float(r["gt_ratio"])
        blurred_full = img.filter(ImageFilter.GaussianBlur(radius=max(25, int(round(0.04 * max(w, h))))))

        negs_out: List[Dict[str, Any]] = []
        for c in r["neg_candidates"]:
            ph = c["phrase"]
            box = c["box"]
            dist_box = c["dist_box"]
            p_u = unary_verify_prompt(ph)
            p_q = question_conditioned_verify_prompt(r["question"], ph)

            crop = fit_budget(crop_safe(img, box), p_verify, min_verify)
            mu_t, _ = verifier.yes_no_margin_single(crop, p_u)
            mq_t, _ = verifier.yes_no_margin_single(crop, p_q)

            marked_orig = fit_budget(draw_red_box(img, box), p_low)
            parts_orig = [
                ("text", "Full image (red box marks candidate region):"),
                ("img", marked_orig),
                ("text", "Zoomed candidate region:"),
                ("img", crop),
            ]
            mu_do, _ = verifier.yes_no_margin_parts(parts_orig + [("text", p_u)])
            mq_do, _ = verifier.yes_no_margin_parts(parts_orig + [("text", p_q)])

            erased_dist, dist_ratio = erase_box_outside_cand_and_gt(
                img, blurred_full, dist_box, gt_px, box, gt_bboxes
            )
            marked_dist = fit_budget(draw_red_box(erased_dist, box), p_low)
            parts_dist = [
                ("text", "Full image (red box marks candidate region):"),
                ("img", marked_dist),
                ("text", "Zoomed candidate region:"),
                ("img", crop),
            ]
            mu_dd, _ = verifier.yes_no_margin_parts(parts_dist + [("text", p_u)])
            mq_dd, _ = verifier.yes_no_margin_parts(parts_dist + [("text", p_q)])

            erased_gt = erase_gt_outside_cand(img, blurred_full, gt_bboxes, box)
            marked_gt = fit_budget(draw_red_box(erased_gt, box), p_low)
            parts_gt = [
                ("text", "Full image (red box marks candidate region):"),
                ("img", marked_gt),
                ("text", "Zoomed candidate region:"),
                ("img", crop),
            ]
            mu_dg, _ = verifier.yes_no_margin_parts(parts_gt + [("text", p_u)])
            mq_dg, _ = verifier.yes_no_margin_parts(parts_gt + [("text", p_q)])

            negs_out.append(
                {
                    "gt_mask_ratio": round(gt_ratio, 5),
                    "dist_mask_ratio": round(dist_ratio, 5),
                    "tight_u": round(mu_t, 4),
                    "dual_orig_u": round(mu_do, 4),
                    "dual_dist_u": round(mu_dd, 4),
                    "dual_gt_u": round(mu_dg, 4),
                    "tight_q": round(mq_t, 4),
                    "dual_orig_q": round(mq_do, 4),
                    "dual_dist_q": round(mq_dd, 4),
                    "dual_gt_q": round(mq_dg, 4),
                }
            )

        poss_out: List[Dict[str, Any]] = []
        for c in r["pos_candidates"]:
            ph = c["phrase"]
            box = c["box"]
            p_u = unary_verify_prompt(ph)
            p_q = question_conditioned_verify_prompt(r["question"], ph)
            crop = fit_budget(crop_safe(img, box), p_verify, min_verify)
            mu_t, _ = verifier.yes_no_margin_single(crop, p_u)
            mq_t, _ = verifier.yes_no_margin_single(crop, p_q)
            marked_orig = fit_budget(draw_red_box(img, box), p_low)
            parts_orig = [
                ("text", "Full image (red box marks candidate region):"),
                ("img", marked_orig),
                ("text", "Zoomed candidate region:"),
                ("img", crop),
            ]
            mu_do, _ = verifier.yes_no_margin_parts(parts_orig + [("text", p_u)])
            mq_do, _ = verifier.yes_no_margin_parts(parts_orig + [("text", p_q)])
            poss_out.append(
                {
                    "tight_u": round(mu_t, 4),
                    "dual_orig_u": round(mu_do, 4),
                    "tight_q": round(mq_t, 4),
                    "dual_orig_q": round(mq_do, 4),
                }
            )

        peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if torch.cuda.is_available() else 0.0
        torch.cuda.empty_cache()
        append_jsonl(
            log_path,
            {
                "id": r["id"],
                "category": r["category"],
                "peak_vram_gb": peak_gb,
                "negs": negs_out,
                "poss": poss_out,
            },
        )

    verifier.unload()


def aggregate_model(out_dir: Path, num_shards: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for sid in range(num_shards):
        rows.extend(read_jsonl(out_dir / f"eval_s{sid}.jsonl"))

    neg_flat: List[Dict[str, Any]] = []
    pos_flat: List[Dict[str, Any]] = []
    peak_vram = 0.0
    for r in rows:
        peak_vram = max(peak_vram, float(r.get("peak_vram_gb", 0.0)))
        for c in r.get("negs", []):
            cc = dict(c)
            cc["sample_id"] = r["id"]
            neg_flat.append(cc)
        for c in r.get("poss", []):
            cc = dict(c)
            cc["sample_id"] = r["id"]
            pos_flat.append(cc)

    df_neg = pd.DataFrame(neg_flat)
    df_pos = pd.DataFrame(pos_flat)
    n_nan = int(df_neg.isna().sum().sum() + df_pos.isna().sum().sum()) if len(df_neg) else 0
    df_neg_clean = df_neg.dropna() if len(df_neg) else df_neg
    df_pos_clean = df_pos.dropna() if len(df_pos) else df_pos

    out: Dict[str, Any] = {
        "n_neg_boxes": int(len(df_neg_clean)),
        "n_neg_images": int(df_neg_clean["sample_id"].nunique()) if len(df_neg_clean) else 0,
        "n_pos_boxes": int(len(df_pos_clean)),
        "n_pos_images": int(df_pos_clean["sample_id"].nunique()) if len(df_pos_clean) else 0,
        "n_nan_values": n_nan,
        "peak_vram_gb_max": round(peak_vram, 2),
        "mean_gt_mask_ratio": round(float(df_neg_clean["gt_mask_ratio"].mean()), 5) if len(df_neg_clean) else 0.0,
        "mean_dist_mask_ratio": round(float(df_neg_clean["dist_mask_ratio"].mean()), 5) if len(df_neg_clean) else 0.0,
    }

    for key, suf in [("unary", "u"), ("mloc", "q")]:
        c_t, c_do, c_dd, c_dg = f"tight_{suf}", f"dual_orig_{suf}", f"dual_dist_{suf}", f"dual_gt_{suf}"
        y_true = np.concatenate([np.ones(len(df_pos_clean)), np.zeros(len(df_neg_clean))])
        s_t = np.concatenate([df_pos_clean[c_t].values, df_neg_clean[c_t].values])
        s_do = np.concatenate([df_pos_clean[c_do].values, df_neg_clean[c_do].values])
        auc_t = round(float(roc_auc_score(y_true, s_t)), 4) if len(df_pos_clean) and len(df_neg_clean) else None
        auc_do = round(float(roc_auc_score(y_true, s_do)), 4) if len(df_pos_clean) and len(df_neg_clean) else None

        out[key] = {
            "tpr_tight": round(float((df_pos_clean[c_t] >= 0.0).mean()), 4) if len(df_pos_clean) else None,
            "tpr_dual_orig": round(float((df_pos_clean[c_do] >= 0.0).mean()), 4) if len(df_pos_clean) else None,
            "auc_tight": auc_t,
            "auc_dual_orig": auc_do,
            "auc_drop": round(float(auc_do - auc_t), 4) if (auc_t is not None and auc_do is not None) else None,
            "fpr_tight": round(float((df_neg_clean[c_t] >= 0.0).mean()), 4),
            "fpr_dual_gt_mask": round(float((df_neg_clean[c_dg] >= 0.0).mean()), 4),
            "fpr_dual_dist_mask": round(float((df_neg_clean[c_dd] >= 0.0).mean()), 4),
            "fpr_dual_orig": round(float((df_neg_clean[c_do] >= 0.0).mean()), 4),
            "mean_margin_tight": round(float(df_neg_clean[c_t].mean()), 3),
            "mean_margin_dual_gt_mask": round(float(df_neg_clean[c_dg].mean()), 3),
            "mean_margin_dual_dist_mask": round(float(df_neg_clean[c_dd].mean()), 3),
            "mean_margin_dual_orig": round(float(df_neg_clean[c_do].mean()), 3),
            "gt_leakage_orig_minus_gt_mask": _paired_cluster_fpr(df_neg_clean, c_dg, c_do),
            "pure_gt_leakage_dist_mask_minus_gt_mask": _paired_cluster_fpr(df_neg_clean, c_dg, c_dd),
            "blur_artifact_orig_minus_dist_mask": _paired_cluster_fpr(df_neg_clean, c_dd, c_do),
            "total_dual_orig_minus_tight": _paired_cluster_fpr(df_neg_clean, c_t, c_do),
        }
    return out


def run_workers(args: argparse.Namespace, num_workers: int) -> None:
    procs = []
    for wid in range(num_workers):
        cmd = [
            sys.executable,
            __file__,
            "--config",
            args.config,
            "--stage",
            "eval",
            "--model-id",
            args.model_id,
            "--tag",
            args.tag,
            "--manifest",
            args.manifest,
            "--worker",
            "--shard-id",
            str(wid),
            "--num-shards",
            str(num_workers),
            "--device",
            f"cuda:{wid}",
        ]
        procs.append(subprocess.Popen(cmd))
        if wid + 1 < num_workers:
            time.sleep(3)
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise SystemExit(f"Worker(s) failed with exit codes {codes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Session 6 Addendum: Cross-family Dual-View Leakage + Distractor Control.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--stage", type=str, required=True, choices=["smoke", "extract_boxes", "eval"])
    parser.add_argument("--model-id", type=str, default="HuggingFaceTB/SmolVLM2-2.2B-Instruct")
    parser.add_argument("--tag", type=str, default="smolvlm2_2b")
    parser.add_argument("--manifest", type=str, default="outputs/session6/vstar_frozen_boxes.json")
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    if args.stage == "smoke":
        run_preflight_smoke(args.model_id, cfg["models"]["dtype"], device=args.device)
        return

    manifest_path = Path(args.manifest)
    if args.stage == "extract_boxes":
        extract_frozen_boxes(cfg, manifest_path, device=args.device)
        return

    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "session6" / args.tag)
    res_dir = ensure_dir(cfg["paths"]["results_dir"])

    if args.worker:
        worker_eval_model(args.model_id, cfg, manifest_path, out_dir, args.shard_id, args.num_shards, args.device)
        return

    n_workers = args.num_gpus if args.num_gpus is not None else max(1, torch.cuda.device_count())
    from huggingface_hub import snapshot_download

    print(f"[Session6/{args.tag}] Pre-caching {args.model_id}...")
    snapshot_download(args.model_id)

    t0 = time.perf_counter()
    run_workers(args, n_workers)
    elapsed = round(time.perf_counter() - t0, 1)

    summary = aggregate_model(out_dir, n_workers)
    summary["model_id"] = args.model_id
    summary["tag"] = args.tag
    summary["manifest"] = str(manifest_path)
    summary["elapsed_s"] = elapsed

    out_json = res_dir / f"session6_{args.tag}_distractor_ctrl_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n================ SESSION 6 [{args.tag}] SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"SAVED_TO: {out_json}")


if __name__ == "__main__":
    main()
