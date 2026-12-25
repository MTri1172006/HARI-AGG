"""Unified inference pipeline covering the entire HARI-AAG ablation ladder and baselines.

Supported methods (all evaluated on the EXACT same Qwen3-VL-2B backbone):
    - b1_05mp        : Global 0.5 MP baseline
    - b2_1mp         : Global 1.0 MP baseline
    - b2_2mp         : Global 2.0 MP baseline
    - b2_native      : Near-native ~3.4 MP baseline
    - activescope_2b : Training-free attention peak + 2-round interference suppression on 2B
    - hari_v2        : Original HARI v2 ([:1], global early-stop p>=0.99, unary p_yes>=0.5, union)
    - hari_pool      : HARI v2 + Full-Pool (no [:1], no early-stop, NMS, still unary p_yes)
    - hari_mloc      : Full-Pool + FP32 Question-Conditioned Logit-Margin m_loc (no tie-break)
    - hari_rand_tie  : Full-Pool + m_loc + Random Tie-Break (mandatory control!)
    - hari_aag       : Full HARI-AAG (Full-Pool + m_loc + Lazy Causal-Safe Attention Arbitration
                       + Plural/Counting Bypass + Cross Effective-Resolution Guard)
"""

from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from .attention import RelativeAttentionArbitrator
from .grounder import build_overlapping_tiles, ground_full_pool
from .models import FlorenceGrounderModel, QwenVLM
from .prompts import (
    extract_referring_span,
    is_multi_instance_question,
    mcq_prompt,
    open_ended_prompt,
    parse_target_phrases,
    target_extraction_prompt,
    unary_verify_prompt,
)
from .utils import (
    box_area_ratio,
    crop_safe,
    expand_box,
    fit_budget,
    format_box_norm,
    iou,
    roi_metrics,
    union_box,
)
from .verifier import find_tie_set, score_candidate_pool


class HARIAAGPipeline:
    def __init__(
        self,
        vlm: QwenVLM,
        grounder: Optional[FlorenceGrounderModel],
        cfg: Dict[str, Any],
    ) -> None:
        self.vlm = vlm
        self.grounder = grounder
        self.cfg = cfg

        b = cfg["budgets"]
        self.tok = int(b["tok_pixels"])
        self.p_low = int(b["global_low_tokens"]) * self.tok
        self.p_mid = int(b["mid_tokens"]) * self.tok
        self.p_2mp = int(b["hires_2mp_tokens"]) * self.tok
        self.p_native = int(b["native_tokens"]) * self.tok
        self.p_verify = int(b["verify_crop_tokens"]) * self.tok
        self.min_crop = int(b["min_crop_pixels"])
        self.min_verify = int(b["min_verify_pixels"])

        att_cfg = cfg["attention"]
        self.arbitrator = RelativeAttentionArbitrator(
            vlm=vlm,
            layers=att_cfg["layers"],
            global_low_pixels=self.p_low,
            eps=float(att_cfg["eps"]),
            box_pad_cells=int(att_cfg["box_pad_cells"]),
            generic_prompt=str(att_cfg["generic_prompt"]),
        )

    def _answer(
        self,
        parts: Sequence[Tuple[str, Any]],
        sample: Dict[str, Any],
        max_open_tokens: int = 32,
    ) -> Dict[str, Any]:
        if sample["task_type"] == "mcq":
            q_txt = mcq_prompt(sample["question"], sample["options"])
            probs, n_tok = self.vlm.ask_mcq_probs(
                list(parts) + [("text", q_txt)], len(sample["options"])
            )
            pred = "ABCDEF"[int(np.argmax(probs))]
            return {
                "pred": pred,
                "probs": probs.tolist(),
                "vis_tokens": n_tok,
                "correct": int(pred == sample["gt"]),
            }
        else:
            q_txt = open_ended_prompt(sample["question"])
            ans, n_tok = self.vlm.ask_text(
                list(parts) + [("text", q_txt)], max_new_tokens=max_open_tokens
            )
            gt_norm = str(sample["gt"]).strip().lower()
            pred_norm = ans.strip().lower()
            # Exact / substring match proxy; official Visual CoT evaluation uses LLM judge
            exact = int(gt_norm == pred_norm or (len(gt_norm) >= 2 and gt_norm in pred_norm))
            return {
                "pred": ans,
                "probs": None,
                "vis_tokens": n_tok,
                "correct": exact,
            }

    def extract_targets(self, question: str) -> Tuple[List[str], str]:
        prompt = target_extraction_prompt(question)
        raw, _ = self.vlm.ask_text([("text", prompt)], max_new_tokens=24)
        phrases = parse_target_phrases(raw, max_phrases=int(self.cfg["grounding"]["max_phrases"]))
        return phrases, raw

    def _build_visual_parts(
        self,
        img: Image.Image,
        rois: Sequence[Sequence[float]],
        phrases: Optional[Sequence[str]] = None,
        override_mode: Optional[str] = None,
    ) -> Tuple[List[Tuple[str, Any]], str]:
        """Assemble visual inputs from selected ROIs, applying the cross effective-resolution guard."""
        if not rois:
            return [("img", fit_budget(img, self.p_native))], "fallback_native"

        w, h = img.size
        ub = union_box(
            rois,
            w,
            h,
            margin=float(self.cfg["grounding"]["expand_margin"]),
            min_pad=float(self.cfg["grounding"]["min_pad_px"]),
        )
        u_area = box_area_ratio(ub, w, h)
        cap = float(self.cfg["cross_policy"]["magnification_area_cap"])
        mode = override_mode or str(self.cfg["cross_policy"]["large_union_mode"])

        if override_mode is None and u_area <= cap:
            mode = "union"

        if mode == "union":
            zoom = fit_budget(crop_safe(img, ub), self.p_mid, self.min_crop)
            parts = [
                ("text", "Full image:"),
                ("img", fit_budget(img, self.p_low)),
                ("text", "Zoomed region around the relevant objects:"),
                ("img", zoom),
            ]
            return parts, "roi_union"

        if mode == "crops_text_coords":
            parts: List[Tuple[str, Any]] = [
                ("text", "Full image:"),
                ("img", fit_budget(img, self.p_low)),
            ]
            per_crop_budget = max(self.min_crop, self.p_mid // max(1, len(rois)))
            for idx, box in enumerate(rois):
                label = phrases[idx] if phrases and idx < len(phrases) else f"object {idx + 1}"
                coord_str = format_box_norm(box, w, h)
                parts.append(
                    ("text", f"Zoomed region {idx + 1} ({label}, box {coord_str} in [0..1000]):")
                )
                parts.append(("img", fit_budget(crop_safe(img, box), per_crop_budget, self.min_crop)))
            return parts, "roi_crops_coords"

        # Default safe fallback when union exceeds effective magnification cap
        return [("img", fit_budget(img, self.p_native))], "fallback_large_union_native"

    def run_global(self, img: Image.Image, sample: Dict[str, Any], budget_pixels: int) -> Dict[str, Any]:
        t0 = time.perf_counter()
        res = self._answer([("img", fit_budget(img, budget_pixels))], sample)
        res.update(
            route="global",
            rois=[],
            latency=time.perf_counter() - t0,
            t_roi=0.0,
        )
        return res

    def search_hari_v2_rois(self, img: Image.Image, question: str) -> Dict[str, Any]:
        assert self.grounder is not None
        gcfg = self.cfg["grounding"]
        vcfg = self.cfg["verification"]
        w, h = img.size

        t0 = time.perf_counter()
        phrases, raw_targets = self.extract_targets(question)
        rois: List[List[float]] = []
        pys: List[float] = []
        n_flo = 0
        n_stop = 0

        for ph in phrases:
            best = None
            stopped = False
            g_boxes = self.grounder.ground_single(img, ph)[:1]
            n_flo += 1
            if g_boxes:
                eb = expand_box(g_boxes[0], w, h, gcfg["expand_margin"], gcfg["min_pad_px"])
                if box_area_ratio(eb, w, h) < gcfg["max_box_area_ratio"]:
                    crop = fit_budget(crop_safe(img, eb), self.p_verify, self.min_verify)
                    _, py = self.vlm.yes_no_margin_single(crop, unary_verify_prompt(ph))
                    best = (py, eb, "global")
                    stopped = py >= float(vcfg["hari_v2_early_stop_p"])
            if not stopped:
                for tag, tile, x_off, y_off in build_overlapping_tiles(
                    img, k=int(gcfg["tile_grid"]), overlap=float(gcfg["tile_overlap"])
                ):
                    bb = self.grounder.ground_single(tile, ph)[:1]
                    n_flo += 1
                    if bb:
                        mapped = [bb[0][0] + x_off, bb[0][1] + y_off, bb[0][2] + x_off, bb[0][3] + y_off]
                        eb = expand_box(mapped, w, h, gcfg["expand_margin"], gcfg["min_pad_px"])
                        if box_area_ratio(eb, w, h) < gcfg["max_box_area_ratio"]:
                            crop = fit_budget(crop_safe(img, eb), self.p_verify, self.min_verify)
                            _, py = self.vlm.yes_no_margin_single(crop, unary_verify_prompt(ph))
                            if best is None or py > best[0]:
                                best = (py, eb, tag)
            else:
                n_stop += 1

            if best is not None and all(iou(best[1], r) < float(gcfg["nms_iou_thresh"]) for r in rois):
                rois.append(best[1])
                pys.append(best[0])

        t_roi = time.perf_counter() - t0
        trust = bool(rois) and min(pys) >= float(vcfg["hari_v2_trust_th"])
        return {
            "rois": rois,
            "pys": pys,
            "phrases": phrases,
            "raw_targets": raw_targets,
            "min_p": min(pys) if pys else None,
            "trust": trust,
            "n_flo": n_flo,
            "n_stop": n_stop,
            "t_roi": t_roi,
        }

    def run_hari_v2(self, img: Image.Image, sample: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        sr = self.search_hari_v2_rois(img, sample["question"])
        if sr["trust"]:
            parts, route = self._build_visual_parts(img, sr["rois"], sr["phrases"], override_mode="union")
        else:
            parts, route = [("img", fit_budget(img, self.p_native))], "fallback_native"

        res = self._answer(parts, sample)
        res.update(
            route=route,
            rois=sr["rois"],
            phrases=sr["phrases"],
            raw_targets=sr["raw_targets"],
            min_p=sr["min_p"],
            n_flo=sr["n_flo"],
            n_stop=sr["n_stop"],
            t_roi=sr["t_roi"],
            latency=time.perf_counter() - t0,
        )
        res.update(roi_metrics(sr["rois"], sample.get("bbox"), img.size))
        return res

    def run_hari_aag_variant(
        self,
        img: Image.Image,
        sample: Dict[str, Any],
        variant: str = "hari_aag",
    ) -> Dict[str, Any]:
        """Run ablation variants: hari_pool | hari_mloc | hari_rand_tie | hari_aag."""
        assert self.grounder is not None
        gcfg = self.cfg["grounding"]
        vcfg = self.cfg["verification"]
        w, h = img.size

        verify_mode = "unary" if variant == "hari_pool" else "question_conditioned"
        tau = float(vcfg["tau_margin"])
        delta = float(vcfg["delta_tie"])
        use_tie_break = variant in ("hari_rand_tie", "hari_aag")
        rng = random.Random(f"{self.cfg['seed']}-{sample['id']}")

        t0 = time.perf_counter()
        phrases, raw_targets = self.extract_targets(sample["question"])
        bypass_tiebreak = is_multi_instance_question(sample["question"], phrases)

        selected_rois: List[List[float]] = []
        selected_phrases: List[str] = []
        phrase_logs: List[Dict[str, Any]] = []
        n_flo_forwards = 0
        n_verify_crops = 0
        n_ties_triggered = 0
        any_phrase_failed = False

        img_cache_id = hash(sample["image"])

        for ph in phrases:
            pool, g_stats = ground_full_pool(
                self.grounder,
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
            n_flo_forwards += g_stats["n_flo_forwards"]

            scored, v_stats = score_candidate_pool(
                self.vlm,
                img,
                pool,
                phrase=ph,
                question=sample["question"],
                mode=verify_mode,
                verify_max_pixels=self.p_verify,
                verify_min_pixels=self.min_verify,
                batch_size=int(vcfg["batch_size"]),
            )
            n_verify_crops += v_stats["n_verify_crops"]

            passed, tie_set = find_tie_set(scored, tau_margin=tau, delta_tie=delta)
            span = extract_referring_span(sample["question"], ph)

            if not passed:
                any_phrase_failed = True
                phrase_logs.append(
                    {"phrase": ph, "span": span, "n_pool": len(pool), "n_passed": 0, "tie": False}
                )
                continue

            if bypass_tiebreak and variant == "hari_aag":
                # Keep ALL verified boxes for counting/plural/multi-same-class queries
                chosen_list = passed
                tie_triggered = False
                attn_densities = None
            elif use_tie_break and len(tie_set) >= 2:
                tie_triggered = True
                n_ties_triggered += 1
                if variant == "hari_rand_tie":
                    chosen_list = [rng.choice(tie_set)]
                    attn_densities = None
                else:
                    winner, attn_densities, _ = self.arbitrator.arbitrate_tie(
                        img,
                        sample["question"],
                        span,
                        tie_set,
                        cache_generic_for_id=img_cache_id,
                    )
                    chosen_list = [winner]
            else:
                chosen_list = [passed[0]]
                tie_triggered = False
                attn_densities = None

            for ch in chosen_list:
                if all(iou(ch["box"], r) < float(gcfg["nms_iou_thresh"]) for r in selected_rois):
                    selected_rois.append(ch["box"])
                    selected_phrases.append(ph)

            phrase_logs.append(
                {
                    "phrase": ph,
                    "span": span,
                    "n_pool": len(pool),
                    "n_passed": len(passed),
                    "n_tie": len(tie_set),
                    "tie_triggered": tie_triggered,
                    "top_m_loc": passed[0]["m_loc"],
                    "attn_densities": attn_densities,
                }
            )

        t_roi = time.perf_counter() - t0
        if not selected_rois or any_phrase_failed:
            parts, route = [("img", fit_budget(img, self.p_native))], "fallback_native"
        else:
            # Legacy hari_pool/hari_mloc keep standard union; hari_aag applies cross magnification guard
            override = None if variant == "hari_aag" else "union"
            parts, route = self._build_visual_parts(
                img, selected_rois, selected_phrases, override_mode=override
            )

        res = self._answer(parts, sample)
        res.update(
            route=route,
            rois=selected_rois,
            phrases=phrases,
            raw_targets=raw_targets,
            bypass_tiebreak=bypass_tiebreak,
            n_flo_forwards=n_flo_forwards,
            n_verify_crops=n_verify_crops,
            n_ties_triggered=n_ties_triggered,
            phrase_logs=phrase_logs,
            t_roi=t_roi,
            latency=time.perf_counter() - t0,
        )
        res.update(roi_metrics(selected_rois, sample.get("bbox"), img.size))
        return res

    def run_activescope_2b(
        self,
        img: Image.Image,
        sample: Dict[str, Any],
        max_rounds: int = 3,
    ) -> Dict[str, Any]:
        """Lightweight ActiveScope-style baseline on the EXACT same Qwen3-VL-2B backbone.

        Iteratively localizes via relative attention peak on target noun, verifies crop via
        m_loc, and suppresses attention over rejected regions for up to `max_rounds`.
        """
        t0 = time.perf_counter()
        phrases, raw_targets = self.extract_targets(sample["question"])
        tau = float(self.cfg["verification"]["tau_margin"])
        img_cache_id = hash(sample["image"])
        rois: List[List[float]] = []

        for ph in phrases:
            span = extract_referring_span(sample["question"], ph)
            a_rel = self.arbitrator.compute_relative_attention_map(
                img, sample["question"], span, cache_generic_for_id=img_cache_id
            )
            suppressed: List[List[float]] = []
            best_box = None
            best_m = -1e9
            for _ in range(max_rounds):
                cand_box = self.arbitrator.propose_peak_box_from_attention(
                    a_rel, img.size, box_frac=0.25, suppress_boxes=suppressed
                )
                scored, _ = score_candidate_pool(
                    self.vlm,
                    img,
                    [{"box": cand_box, "src": "attn"}],
                    phrase=ph,
                    question=sample["question"],
                    mode="question_conditioned",
                    verify_max_pixels=self.p_verify,
                    verify_min_pixels=self.min_verify,
                    batch_size=1,
                )
                m = scored[0]["m_loc"]
                if m > best_m:
                    best_m, best_box = m, cand_box
                if m >= tau:
                    break
                suppressed.append(cand_box)
            if best_box is not None and best_m >= tau:
                rois.append(best_box)

        t_roi = time.perf_counter() - t0
        parts, route = self._build_visual_parts(img, rois, phrases, override_mode="union" if rois else None)
        res = self._answer(parts, sample)
        res.update(
            route=route,
            rois=rois,
            phrases=phrases,
            raw_targets=raw_targets,
            t_roi=t_roi,
            latency=time.perf_counter() - t0,
        )
        res.update(roi_metrics(rois, sample.get("bbox"), img.size))
        return res

    def run_method(self, method: str, img: Image.Image, sample: Dict[str, Any]) -> Dict[str, Any]:
        if method == "b1_05mp":
            return self.run_global(img, sample, self.p_low)
        if method == "b2_1mp":
            return self.run_global(img, sample, self.p_mid)
        if method == "b2_2mp":
            return self.run_global(img, sample, self.p_2mp)
        if method == "b2_native":
            return self.run_global(img, sample, self.p_native)
        if method == "activescope_2b":
            return self.run_activescope_2b(img, sample)
        if method == "hari_v2":
            return self.run_hari_v2(img, sample)
        if method in ("hari_pool", "hari_mloc", "hari_rand_tie", "hari_aag"):
            return self.run_hari_aag_variant(img, sample, variant=method)
        raise ValueError(f"Unknown method: {method}")
