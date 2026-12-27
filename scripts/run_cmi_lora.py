from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cmi_data import (
    _blur_image,
    assert_disjoint_splits,
    build_counterfactual_views,
    direct_grounding_prompt,
    draw_red_box,
    dual_view_ref_prompt,
    filter_disjoint_train_records,
    is_superlative_or_ordinal,
    pick_real_object_distractor,
    tight_ref_prompt,
)
from src.cmi_loss import (
    anchor_bce_loss,
    causal_monotonicity_hinge,
    compute_arm_loss,
    listwise_ce_loss,
    matched_tpr_cluster_leakage,
    parse_qwen_bbox_output,
    symmetric_invariance_l2,
    tpr_at_fpr,
    write_checksums,
)
from src.models import resolve_dtype
from src.utils import (
    append_jsonl,
    box_area_ratio,
    crop_safe,
    ensure_dir,
    fit_budget,
    iou,
    load_config,
    read_jsonl,
    set_seed,
)


def _single_token_ids(tk: Any, variants: Sequence[str]) -> List[int]:
    ids: List[int] = []
    for s in variants:
        enc = tk.encode(s, add_special_tokens=False)
        if len(enc) == 1 and enc[0] not in ids:
            ids.append(int(enc[0]))
    return ids


class CMIVerifierModel:
    def __init__(
        self,
        model_id: str,
        dtype: str = "bfloat16",
        device: str = "cuda:0",
        lora_cfg: Optional[Dict[str, Any]] = None,
        adapter_path: Optional[str] = None,
        use_grad_ckpt: bool = False,
    ) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()

        self.model_id = model_id
        self.dtype = resolve_dtype(dtype)
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        try:
            base = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=self.dtype, device_map=device
            )
        except TypeError:
            base = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=self.dtype, device_map=device
            )

        if adapter_path is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(base, adapter_path).eval()
        elif lora_cfg is not None:
            from peft import LoraConfig, get_peft_model

            base.requires_grad_(False)
            if use_grad_ckpt and hasattr(base, "gradient_checkpointing_enable"):
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if hasattr(base, "enable_input_require_grads"):
                    base.enable_input_require_grads()
            cfg = LoraConfig(
                r=int(lora_cfg["lora_r"]),
                lora_alpha=int(lora_cfg["lora_alpha"]),
                lora_dropout=float(lora_cfg["lora_dropout"]),
                target_modules=list(lora_cfg["target_modules"]),
                bias="none",
            )
            self.model = get_peft_model(base, cfg)
            # Freeze ViT even if projection names overlap across vision/text submodules.
            for name, param in self.model.named_parameters():
                if "visual" in name or "vision" in name:
                    param.requires_grad_(False)
        else:
            self.model = base.eval()

        tk = self.processor.tokenizer
        self.yes_ids = _single_token_ids(tk, ("Yes", " Yes"))
        self.no_ids = _single_token_ids(tk, ("No", " No"))
        assert self.yes_ids and self.no_ids

    def _build_inputs(self, parts: Sequence[Tuple[str, Any]]) -> Dict[str, torch.Tensor]:
        content = [
            {"type": "text", "text": val} if kind == "text" else {"type": "image", "image": val}
            for kind, val in parts
        ]
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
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

    def _build_batch_inputs(self, batch_parts: Sequence[Sequence[Tuple[str, Any]]]) -> Dict[str, torch.Tensor]:
        messages_batch = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": val} if kind == "text" else {"type": "image", "image": val}
                        for kind, val in parts
                    ],
                }
            ]
            for parts in batch_parts
        ]
        self.processor.tokenizer.padding_side = "left"
        inputs = self.processor.apply_chat_template(
            messages_batch,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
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

    def margin_tensor(self, parts: Sequence[Tuple[str, Any]]) -> torch.Tensor:
        inputs = self._build_inputs(parts)
        logits = self.model(**inputs, use_cache=False).logits[0, -1].float()
        ly = torch.logsumexp(logits[self.yes_ids], dim=0)
        ln = torch.logsumexp(logits[self.no_ids], dim=0)
        return ly - ln

    def margins_batch(self, batch_parts: Sequence[Sequence[Tuple[str, Any]]]) -> torch.Tensor:
        if len(batch_parts) == 1:
            return self.margin_tensor(batch_parts[0]).unsqueeze(0)
        inputs = self._build_batch_inputs(batch_parts)
        logits = self.model(**inputs, use_cache=False).logits[:, -1, :].float()
        ly = torch.logsumexp(logits[:, self.yes_ids], dim=-1)
        ln = torch.logsumexp(logits[:, self.no_ids], dim=-1)
        return ly - ln

    @torch.no_grad()
    def margin_eval(self, parts: Sequence[Tuple[str, Any]]) -> float:
        return float(self.margin_tensor(parts).item())

    @torch.no_grad()
    def margins_eval_batch(
        self, batch_parts: Sequence[Sequence[Tuple[str, Any]]], batch_size: int = 4
    ) -> List[float]:
        out: List[float] = []
        bs = max(1, int(batch_size))
        for i in range(0, len(batch_parts), bs):
            chunk = batch_parts[i : i + bs]
            vals = self.margins_batch(chunk)
            out.extend(float(x) for x in vals.detach().cpu().tolist())
        return out

    @torch.no_grad()
    def direct_ground(self, img: Image.Image, expr: str, max_pixels: int = 524288) -> Optional[List[float]]:
        w, h = img.size
        parts = [("img", fit_budget(img, max_pixels)), ("text", direct_grounding_prompt(expr))]
        inputs = self._build_inputs(parts)
        out = self.model.generate(**inputs, max_new_tokens=32, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1] :]
        text = self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
        return parse_qwen_bbox_output(text, w, h)


def _dual_parts(global_img: Image.Image, crop_img: Image.Image, expr: str) -> List[Tuple[str, Any]]:
    return [
        ("text", "Image 1 (full scene with red candidate box):"),
        ("img", global_img),
        ("text", "Image 2 (zoomed candidate crop):"),
        ("img", crop_img),
        ("text", dual_view_ref_prompt(expr)),
    ]


def stage_prepare(cfg: Dict[str, Any], train_in: Path, eval_ins: Sequence[Path], out_dir: Path) -> None:
    ensure_dir(out_dir)
    train_raw = read_jsonl(train_in)
    eval_splits = [read_jsonl(p) for p in eval_ins]
    eval_img_ids = [r["image_id"] for sp in eval_splits for r in sp if "image_id" in r]
    kept, removed = filter_disjoint_train_records(train_raw, eval_img_ids)
    assert_disjoint_splits(kept, eval_splits)

    rng = random.Random(int(cfg["seed"]))
    rng.shuffle(kept)
    kept = kept[: int(cfg["train"]["max_train_pools"])]
    out_train = out_dir / "train_disjoint.jsonl"
    if out_train.exists():
        out_train.unlink()
    for r in kept:
        r["is_superlative"] = is_superlative_or_ordinal(r["expr"])
        append_jsonl(out_train, r)

    meta = {
        "train_raw": len(train_raw),
        "removed_overlap_images": removed,
        "train_kept": len(kept),
        "eval_files": [str(p) for p in eval_ins],
        "superlative_frac": round(float(np.mean([r["is_superlative"] for r in kept])), 4) if kept else 0.0,
    }
    (out_dir / "prepare_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_checksums(out_dir, ["train_disjoint.jsonl", "prepare_summary.json"])
    print(json.dumps(meta, indent=2))


def stage_train(
    cfg: Dict[str, Any],
    arm: str,
    seed: int,
    train_manifest: Path,
    out_dir: Path,
    max_steps_override: Optional[int] = None,
    use_grad_ckpt: bool = False,
    batched: bool = True,
) -> None:
    set_seed(seed)
    run_dir = ensure_dir(out_dir / f"{arm}_s{seed}")
    records = read_jsonl(train_manifest)
    if not records:
        raise ValueError(f"Empty training manifest: {train_manifest}")

    mcfg = cfg["model"]
    bcfg = cfg["budgets"]
    tcfg = cfg["train"]

    verifier = CMIVerifierModel(
        model_id=mcfg["vlm_id"],
        dtype=mcfg["dtype"],
        device=mcfg["device"],
        lora_cfg=mcfg,
        use_grad_ckpt=use_grad_ckpt,
    )
    verifier.model.train()

    params = [p for p in verifier.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    max_steps = int(max_steps_override) if max_steps_override is not None else int(tcfg["max_steps"])
    grad_accum = int(tcfg["grad_accum"])
    warmup = max(1, int(max_steps * float(tcfg["warmup_ratio"])))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(max_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(seed)
    log_path = run_dir / "train_steps.jsonl"
    if log_path.exists():
        log_path.unlink()

    step = 0
    accum = 0
    opt.zero_grad(set_to_none=True)
    pbar = tqdm(total=max_steps, desc=f"Train[{arm}|s{seed}]")
    t0 = time.perf_counter()
    running_stats: Dict[str, List[float]] = {}
    alpha_bce = float(tcfg["alpha_bce"])
    lambda_mono = float(tcfg["lambda_mono"])
    use_stop_grad = bool(tcfg["use_stop_grad"])

    while step < max_steps:
        rec = records[rng.randrange(len(records))]
        img = Image.open(rec["image"]).convert("RGB")
        w, h = img.size
        gt_box = rec["gt_box"]
        negs = list(rec["neg_boxes"])[: int(tcfg["max_neg_per_pool"])]
        if not negs:
            continue

        all_objs = list(rec.get("all_object_boxes", []))
        gt_ratio = box_area_ratio(gt_box, w, h)
        expr = rec["expr"]
        pool_boxes = [gt_box] + negs

        orig_parts: List[List[Tuple[str, Any]]] = []
        dist_parts: List[List[Tuple[str, Any]]] = []
        gt_parts: List[List[Tuple[str, Any]]] = []
        blurred = (
            _blur_image(
                img,
                radius_frac=float(bcfg["blur_radius_frac"]),
                min_radius=float(bcfg["blur_radius_min"]),
            )
            if arm in ("cmi_hinge", "cmi_l2")
            else None
        )

        for idx_b, b in enumerate(pool_boxes):
            crop = fit_budget(crop_safe(img, b), int(bcfg["crop_max_pixels"]), int(bcfg["crop_min_pixels"]))
            g_orig = fit_budget(draw_red_box(img, b), int(bcfg["global_max_pixels"]))
            orig_parts.append(_dual_parts(g_orig, crop, expr))

            if idx_b > 0 and arm in ("cmi_hinge", "cmi_l2"):
                dist_box = pick_real_object_distractor(b, [gt_box], all_objs, gt_ratio, w, h)
                if dist_box is not None:
                    cf = build_counterfactual_views(
                        img,
                        b,
                        [gt_box],
                        dist_box,
                        global_max_pixels=int(bcfg["global_max_pixels"]),
                        crop_max_pixels=int(bcfg["crop_max_pixels"]),
                        crop_min_pixels=int(bcfg["crop_min_pixels"]),
                        blur_radius_frac=float(bcfg["blur_radius_frac"]),
                        blur_radius_min=float(bcfg["blur_radius_min"]),
                        precomputed_blurred=blurred,
                    )
                    dist_parts.append(_dual_parts(cf["global_dist"], cf["crop"], expr))
                    gt_parts.append(_dual_parts(cf["global_gt"], cf["crop"], expr))

        if arm in ("cmi_hinge", "cmi_l2") and not dist_parts:
            continue

        if batched:
            # Additive split: backprop L_orig and L_mono sequentially to keep peak VRAM small.
            pool_m = verifier.margins_batch(orig_parts)
            l_bce = anchor_bce_loss(pool_m[0], pool_m[1:])
            l_rank = listwise_ce_loss(pool_m, 0)
            l_orig = l_bce if arm == "bce_only" else (l_rank + alpha_bce * l_bce)
            (l_orig / float(grad_accum)).backward()

            stats: Dict[str, float] = {
                "loss_bce": float(l_bce.item()),
                "loss_rank": float(l_rank.item()),
                "loss_mono": 0.0,
                "hinge_active_frac": 0.0,
                "mean_m_dist": 0.0,
                "mean_m_gt": 0.0,
                "loss_total": float(l_orig.item()),
            }
            del pool_m, l_bce, l_rank, l_orig

            if arm in ("cmi_hinge", "cmi_l2"):
                with torch.no_grad():
                    m_gt_t = verifier.margins_batch(gt_parts)
                m_dist_t = verifier.margins_batch(dist_parts)
                if arm == "cmi_hinge":
                    l_mono, active, _ = causal_monotonicity_hinge(m_dist_t, m_gt_t, use_stop_grad=use_stop_grad)
                else:
                    l_mono, active, _ = symmetric_invariance_l2(m_dist_t, m_gt_t, use_stop_grad=use_stop_grad)
                if float(l_mono.item()) > 0.0:
                    (lambda_mono * l_mono / float(grad_accum)).backward()
                stats["loss_mono"] = float(l_mono.item())
                stats["hinge_active_frac"] = active
                stats["mean_m_dist"] = float(m_dist_t.mean().item())
                stats["mean_m_gt"] = float(m_gt_t.mean().item())
                stats["loss_total"] += lambda_mono * float(l_mono.item())
                del m_gt_t, m_dist_t, l_mono
        else:
            with torch.no_grad():
                orig_vals = [float(verifier.margin_tensor(po).item()) for po in orig_parts]
                dist_vals = [float(verifier.margin_tensor(pd_p).item()) for pd_p in dist_parts]
                gt_vals = [float(verifier.margin_tensor(pg_p).item()) for pg_p in gt_parts]

            pm_leaf = torch.tensor(orig_vals, dtype=torch.float32, device=verifier.device, requires_grad=True)
            md_leaf = (
                torch.tensor(dist_vals, dtype=torch.float32, device=verifier.device, requires_grad=True)
                if dist_vals
                else None
            )
            mg_leaf = (
                torch.tensor(gt_vals, dtype=torch.float32, device=verifier.device)
                if gt_vals
                else None
            )
            loss_scalar, stats = compute_arm_loss(
                arm=arm,
                pool_margins=pm_leaf,
                pos_idx=0,
                m_dist=md_leaf,
                m_gt=mg_leaf,
                alpha_bce=alpha_bce,
                lambda_mono=lambda_mono,
                use_stop_grad=use_stop_grad,
            )
            (loss_scalar / float(grad_accum)).backward()

            for po, g_val in zip(orig_parts, pm_leaf.grad.detach().tolist()):
                if abs(g_val) > 1e-12:
                    (verifier.margin_tensor(po) * float(g_val)).backward()
            if md_leaf is not None and md_leaf.grad is not None:
                for pd_p, g_val in zip(dist_parts, md_leaf.grad.detach().tolist()):
                    if abs(g_val) > 1e-12:
                        (verifier.margin_tensor(pd_p) * float(g_val)).backward()

        for k, v in stats.items():
            running_stats.setdefault(k, []).append(float(v))
        accum += 1

        if accum >= grad_accum:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            accum = 0
            step += 1
            pbar.update(1)
            if step % int(tcfg["log_every"]) == 0 or step == max_steps or step <= 2:
                mean_st = {k: round(float(np.mean(vs)), 4) for k, vs in running_stats.items()}
                running_stats.clear()
                rec_log = {
                    "step": step,
                    "lr": round(float(sched.get_last_lr()[0]), 7),
                    "grad_norm": round(grad_norm, 4),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    **mean_st,
                }
                append_jsonl(log_path, rec_log)
            if step % 150 == 0 and step < max_steps:
                verifier.model.save_pretrained(str(run_dir / f"ckpt_{step}"))

    pbar.close()
    adapter_dir = run_dir / "adapter"
    verifier.model.save_pretrained(str(adapter_dir))
    peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if torch.cuda.is_available() else 0.0
    summary = {
        "arm": arm,
        "seed": seed,
        "steps": step,
        "peak_vram_gb": peak_gb,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "adapter_dir": str(adapter_dir),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_checksums(run_dir, ["train_steps.jsonl", "train_summary.json"])
    print(f"TRAIN_DONE[{arm}|s{seed}]:", json.dumps(summary))


def stage_eval(
    cfg: Dict[str, Any],
    eval_manifest: Path,
    out_dir: Path,
    tag: str,
    adapter_path: Optional[str] = None,
    target_tpr: Optional[float] = None,
    eval_direct_grounding: bool = False,
    eval_batch_size: int = 4,
    skip_tight: bool = False,
) -> None:
    ensure_dir(out_dir)
    records = read_jsonl(eval_manifest)
    mcfg = cfg["model"]
    bcfg = cfg["budgets"]
    ecfg = cfg["eval"]

    verifier = CMIVerifierModel(
        model_id=mcfg["vlm_id"],
        dtype=mcfg["dtype"],
        device=mcfg["device"],
        adapter_path=adapter_path,
    )
    out_jsonl = out_dir / f"{tag}_boxes.jsonl"
    if out_jsonl.exists():
        out_jsonl.unlink()

    pos_dual: List[float] = []
    pos_tight: List[float] = []
    neg_orig: List[float] = []
    neg_dist: List[float] = []
    neg_gt: List[float] = []
    neg_tight: List[float] = []
    neg_imgs: List[str] = []
    pool_hits: List[int] = []
    pool_sup_hits: List[int] = []
    direct_hits: List[int] = []

    for rec in tqdm(records, desc=f"Eval[{tag}]"):
        img = Image.open(rec["image"]).convert("RGB")
        expr = rec["expr"]
        gt_boxes = rec.get("gt_boxes") or [rec["gt_box"]]
        is_sup = is_superlative_or_ordinal(expr)

        if eval_direct_grounding:
            pred_box = verifier.direct_ground(img, expr, max_pixels=int(bcfg["global_max_pixels"]))
            hit = int(pred_box is not None and max(iou(pred_box, g) for g in gt_boxes) >= float(ecfg["iou_match_thresh"]))
            direct_hits.append(hit)

        needs_cf = any((not bool(c["is_pos"])) and c.get("distractor_box") is not None for c in rec["candidates"])
        blurred = (
            _blur_image(
                img,
                radius_frac=float(bcfg["blur_radius_frac"]),
                min_radius=float(bcfg["blur_radius_min"]),
            )
            if needs_cf
            else None
        )

        tight_parts: List[List[Tuple[str, Any]]] = []
        orig_parts: List[List[Tuple[str, Any]]] = []
        cf_parts: List[List[Tuple[str, Any]]] = []
        cf_map: List[int] = []
        cands = list(rec["candidates"])

        for ci, c in enumerate(cands):
            b = c["box"]
            is_pos = bool(c["is_pos"])
            dist_box = c.get("distractor_box")
            c_expr = str(c.get("phrase") or expr)
            crop = fit_budget(crop_safe(img, b), int(bcfg["crop_max_pixels"]), int(bcfg["crop_min_pixels"]))
            if not skip_tight:
                tight_parts.append([("img", crop), ("text", tight_ref_prompt(c_expr))])

            if is_pos or dist_box is None:
                g_orig = fit_budget(draw_red_box(img, b), int(bcfg["global_max_pixels"]))
                orig_parts.append(_dual_parts(g_orig, crop, c_expr))
            else:
                cf = build_counterfactual_views(
                    img, b, gt_boxes, dist_box,
                    global_max_pixels=int(bcfg["global_max_pixels"]),
                    crop_max_pixels=int(bcfg["crop_max_pixels"]),
                    crop_min_pixels=int(bcfg["crop_min_pixels"]),
                    blur_radius_frac=float(bcfg["blur_radius_frac"]),
                    blur_radius_min=float(bcfg["blur_radius_min"]),
                    precomputed_blurred=blurred,
                )
                orig_parts.append(_dual_parts(cf["global_orig"], cf["crop"], c_expr))
                cf_parts.append(_dual_parts(cf["global_dist"], cf["crop"], c_expr))
                cf_parts.append(_dual_parts(cf["global_gt"], cf["crop"], c_expr))
                cf_map.append(ci)

        tight_scores = (
            verifier.margins_eval_batch(tight_parts, batch_size=eval_batch_size)
            if tight_parts
            else [float("nan")] * len(cands)
        )
        orig_scores = verifier.margins_eval_batch(orig_parts, batch_size=eval_batch_size) if orig_parts else []
        cf_scores = verifier.margins_eval_batch(cf_parts, batch_size=eval_batch_size) if cf_parts else []
        cf_lookup: Dict[int, Tuple[float, float]] = {
            ci: (cf_scores[2 * k], cf_scores[2 * k + 1]) for k, ci in enumerate(cf_map)
        }

        cand_scores: List[Tuple[float, bool]] = []
        for ci, c in enumerate(cands):
            is_pos = bool(c["is_pos"])
            m_tight = tight_scores[ci]
            m_orig = orig_scores[ci]
            m_dist, m_gt = cf_lookup.get(ci, (float("nan"), float("nan")))

            cand_scores.append((m_orig, is_pos))
            row = {
                "id": rec["id"],
                "image_id": str(rec["image_id"]),
                "is_pos": is_pos,
                "is_superlative": is_sup,
                "m_tight": None if math.isnan(m_tight) else round(m_tight, 4),
                "m_orig": round(m_orig, 4),
                "m_dist": None if math.isnan(m_dist) else round(m_dist, 4),
                "m_gt": None if math.isnan(m_gt) else round(m_gt, 4),
            }
            append_jsonl(out_jsonl, row)

            if is_pos:
                pos_dual.append(m_orig)
                if not math.isnan(m_tight):
                    pos_tight.append(m_tight)
            elif not math.isnan(m_dist):
                neg_orig.append(m_orig)
                neg_dist.append(m_dist)
                neg_gt.append(m_gt)
                if not math.isnan(m_tight):
                    neg_tight.append(m_tight)
                neg_imgs.append(str(rec["image_id"]))

        if cand_scores and any(p for _, p in cand_scores):
            top_is_pos = int(max(cand_scores, key=lambda x: x[0])[1])
            pool_hits.append(top_is_pos)
            if is_sup:
                pool_sup_hits.append(top_is_pos)

    eff_tpr = float(target_tpr) if target_tpr is not None else float(np.mean(np.asarray(pos_dual) >= 0.0))
    diff_margin = (np.asarray(neg_dist) - np.asarray(neg_gt)) if neg_dist else np.array([])
    summary = {
        "tag": tag,
        "adapter_path": adapter_path,
        "n_pos": len(pos_dual),
        "n_neg_cf": len(neg_dist),
        "default_tpr_dual": round(float(np.mean(np.asarray(pos_dual) >= 0.0)), 4) if pos_dual else None,
        "ranking_dual": tpr_at_fpr(pos_dual, neg_orig, target_fpr=float(ecfg["target_fpr"])),
        "ranking_tight": tpr_at_fpr(pos_tight, neg_tight, target_fpr=float(ecfg["target_fpr"])) if pos_tight else None,
        "continuous_margin_leakage": {
            "mean_m_dist": round(float(np.mean(neg_dist)), 4),
            "mean_m_gt": round(float(np.mean(neg_gt)), 4),
            "mean_dist_minus_gt": round(float(np.mean(diff_margin)), 4),
            "frac_dist_gt_gt": round(float(np.mean(diff_margin > 0.0)), 4),
        } if neg_dist else None,
        "leakage_dist_vs_gt_matched_tpr": matched_tpr_cluster_leakage(
            pos_dual, neg_dist, neg_gt, neg_imgs, target_tpr=eff_tpr,
            n_boot=int(ecfg["bootstrap_resamples"]), seed=int(cfg["seed"]),
        ) if neg_dist else None,
        "leakage_dist_vs_gt_tpr75": matched_tpr_cluster_leakage(
            pos_dual, neg_dist, neg_gt, neg_imgs, target_tpr=0.75,
            n_boot=int(ecfg["bootstrap_resamples"]), seed=int(cfg["seed"]),
        ) if neg_dist else None,
        "artifact_orig_vs_dist_matched_tpr": matched_tpr_cluster_leakage(
            pos_dual, neg_orig, neg_dist, neg_imgs, target_tpr=eff_tpr,
            n_boot=int(ecfg["bootstrap_resamples"]), seed=int(cfg["seed"]),
        ) if neg_dist else None,
        "top1_selection_acc": round(float(np.mean(pool_hits)), 4) if pool_hits else None,
        "top1_superlative_acc": round(float(np.mean(pool_sup_hits)), 4) if pool_sup_hits else None,
        "direct_grounding_acc_iou50": round(float(np.mean(direct_hits)), 4) if direct_hits else None,
    }
    sum_name = f"{tag}_summary.json"
    sum_path = out_dir / sum_name
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_checksums(out_dir, [f"{tag}_boxes.jsonl", sum_name], out_name=f"{tag}.sha256")
    print(f"EVAL_DONE[{tag}]:", json.dumps(summary, indent=2))
    b64 = base64.b64encode(zlib.compress(sum_path.read_bytes(), level=9)).decode("ascii")
    print(f"B64_START:{sum_name}")
    print(b64)
    print(f"B64_END:{sum_name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/cmi_lora.yaml")
    ap.add_argument("--stage", choices=["prepare", "train", "eval"], required=True)
    ap.add_argument("--arm", choices=["cmi_hinge", "rank_only", "bce_only", "cmi_l2"], default="cmi_hinge")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_in", type=str, default=None)
    ap.add_argument("--eval_ins", type=str, nargs="*", default=[])
    ap.add_argument("--manifest", type=str, default=None)
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--tag", type=str, default="eval_run")
    ap.add_argument("--target_tpr", type=float, default=None)
    ap.add_argument("--eval_direct_grounding", action="store_true")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--no_batch", action="store_true")
    ap.add_argument("--eval_batch_size", type=int, default=4)
    ap.add_argument("--skip_tight", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["paths"]["out_dir"])

    if args.stage == "prepare":
        stage_prepare(cfg, Path(args.train_in), [Path(p) for p in args.eval_ins], out_dir)
    elif args.stage == "train":
        stage_train(
            cfg,
            args.arm,
            args.seed,
            Path(args.manifest),
            out_dir,
            max_steps_override=args.max_steps,
            use_grad_ckpt=args.grad_ckpt,
            batched=not args.no_batch,
        )
    elif args.stage == "eval":
        stage_eval(
            cfg,
            Path(args.manifest),
            out_dir,
            tag=args.tag,
            adapter_path=args.adapter,
            target_tpr=args.target_tpr,
            eval_direct_grounding=args.eval_direct_grounding,
            eval_batch_size=args.eval_batch_size,
            skip_tight=args.skip_tight,
        )


if __name__ == "__main__":
    main()
