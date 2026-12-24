"""FP32 Logit-Margin Verifier (Question-Conditioned m_loc and Legacy Unary p_yes)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image

from .models import QwenVLM
from .prompts import question_conditioned_verify_prompt, unary_verify_prompt
from .utils import crop_safe, fit_budget


def score_candidate_pool(
    vlm: QwenVLM,
    img: Image.Image,
    candidates: List[Dict[str, Any]],
    phrase: str,
    question: str,
    mode: str = "question_conditioned",
    verify_max_pixels: int = 256 * 1024,
    verify_min_pixels: int = 224 * 224,
    batch_size: int = 4,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Score every candidate box in `candidates` with FP32 logit margin m_loc = z_Yes - z_No.

    Modes:
        - "question_conditioned": HARI-AAG prompt conditioned on full question Q + phrase.
        - "unary": legacy HARI v2 noun-only existence prompt ("Is there a {phrase}?").
    """
    t0 = time.perf_counter()
    if not candidates:
        return [], {"n_verify_crops": 0, "t_verify": 0.0}

    crops: List[Image.Image] = []
    prompts: List[str] = []
    prompt_str = (
        question_conditioned_verify_prompt(question, phrase)
        if mode == "question_conditioned"
        else unary_verify_prompt(phrase)
    )

    for cand in candidates:
        crop = fit_budget(crop_safe(img, cand["box"]), verify_max_pixels, verify_min_pixels)
        crops.append(crop)
        prompts.append(prompt_str)

    scores = vlm.yes_no_margin_batch(crops, prompts, batch_size=batch_size)
    scored: List[Dict[str, Any]] = []
    for cand, (margin, p_yes) in zip(candidates, scores):
        rec = dict(cand)
        rec["m_loc"] = float(margin)
        rec["p_yes"] = float(p_yes)
        scored.append(rec)

    scored.sort(key=lambda c: c["m_loc"], reverse=True)
    return scored, {"n_verify_crops": len(crops), "t_verify": time.perf_counter() - t0}


def find_tie_set(
    scored_candidates: Sequence[Dict[str, Any]],
    tau_margin: float = 0.0,
    delta_tie: float = 1.5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition verified candidates into (passed_tau, tie_band).

    Args:
        scored_candidates: sorted descending by `m_loc` (FP32 logit margin).
        tau_margin: minimum FP32 logit margin to trust a crop (0.0 == p_yes 0.50).
        delta_tie: log-odds band below top-1 within which candidates are considered tied.

    Returns:
        passed: all candidates with m_loc >= tau_margin.
        tie_set: subset of `passed` with (top_m - m_loc) <= delta_tie.
    """
    passed = [c for c in scored_candidates if c["m_loc"] >= tau_margin]
    if not passed:
        return [], []
    top_m = passed[0]["m_loc"]
    tie_set = [c for c in passed if (top_m - c["m_loc"]) <= delta_tie]
    return passed, tie_set
