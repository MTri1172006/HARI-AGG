# Phase 2 Preregistration: `CMI-LoRA` — Causal Monotonicity-Invariance LoRA for Dual-View Crop Verification

- **Timestamp:** `2026-12-26` (committed prior to running any Phase 2 training or OOD evaluation)
- **Phase 1 Status:** **Frozen.** All Phase 1 conclusions, preregistered endpoints (`P1`, `S1`, `S2a/b`, `A1`–`A3`), and 13-slide Beamer deck (`377824a`) remain untouched.
- **Repository:** `https://github.com/MTri1172006/HARI-AGG`
- **Target Hardware:** Google Colab L4 (`24 GB`, `bfloat16`) or Kaggle T4×2 (`float16`), estimated `~2–3h` total for 3-seed primary arms + 1-seed exploratory arms + OOD evaluations.

---

## 1. Scope & Honest Novelty Framing
- **Question:** Can lightweight parameter-efficient adaptation (LoRA, `r = 8`, LLM layers only, frozen ViT) reduce object-specific Dual-View Context Leakage while preserving or improving multi-instance relational proposal ranking out-of-distribution?
- **Novelty Scope:** Low-to-medium. The sole novel modeling component is the **matched-area one-sided causal monotonicity hinge** directly derived from Phase 1's causal leakage audit (`dist − gt`), replacing symmetric invariance so valid comparative/superlative negative evidence (`m_dist < m_gt`) is never penalized.
- **No Premature VQA Claim:** This study tests **verifier leakage mitigation and OOD proposal ranking** only. End-to-end high-resolution VQA (e.g., on the >1,400 unused questions / ~1,087 unused images of `MME-RealWorld-Lite`) is strictly deferred as an exploratory follow-up only if the primary verifier test passes. If `CMI-LoRA` performs equivalently to `Rank-only`, it will be reported verbatim as a negative/null mitigation result alongside Phase 1.

---

## 2. Training Objective & Arms

For each multi-instance training sample `(I_orig, q, b*, {b_k})` with ground-truth box `b*` (`index k*`) and same-class disjoint hard negatives `b⁻` (`IoU(b⁻, b*) = 0`), we construct:
- `I_gt`: `I_orig` with red box around `b⁻` and `b*` Gaussian-blurred outside `b⁻`.
- `I_dist`: `I_orig` with red box around `b⁻` and a **real non-GT object box** (disjoint from both `b⁻` and `b*`) Gaussian-blurred to match `b*`'s masked pixel area.

Using FP32 tokenizer-safe Yes/No log-odds `m(I, b) = logsumexp(z_Yes) - logsumexp(z_No)` under the exact referring-expression dual-view prompt (`src/cmi_data.py`):

$$\mathcal{L}_{\text{CMI}} = \mathcal{L}_{\text{listwise-CE}}\big(\{m(I_{\text{orig}}, b_k)\}_{k=1}^{K},\, k^*\big) + \alpha\,\mathcal{L}_{\text{BCE}}(I_{\text{orig}}, b^*, b^-) + \lambda \cdot \max\Big(0,\; m(I_{\text{dist}}, b^-) - \operatorname{sg}\big(m(I_{\text{gt}}, b^-)\big)\Big)$$

- **Frozen Hyperparameters (`configs/cmi_lora.yaml`):** Backbone `Qwen/Qwen3-VL-2B-Instruct`, LoRA `r = 8`, `lora_alpha = 16`, `lora_dropout = 0.05` on LLM projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), ViT frozen, `α = 0.25`, `λ = 0.50`, `lr = 1e-4`, cosine schedule, `max_steps = 600`, effective batch size `8`, `stop_gradient` enabled on `m_gt`, **no** `BCE(m_gt, 0)` term (to preserve undefined post-mask superlative labels).
- **Mandatory Training Diagnostics:** Log per-step mean `m_dist`, mean `m_gt`, and `%` of batches with hinge `> 0`. Intended mechanism requires `m_dist` decreasing while `m_gt` remains stable.

### Comparison Arms
1. **`CMI-LoRA` (Primary, 3 seeds: `0, 1, 2`):** Full $\mathcal{L}_{\text{CMI}}$ (`listwise-CE + 0.25·BCE + 0.50·hinge`).
2. **`Rank-only` (Primary Control, 3 seeds: `0, 1, 2`):** `listwise-CE + 0.25·BCE` (`λ = 0`) on identical data and step budget.
3. **`BCE-only` (Exploratory, 1 seed: `0`):** Hard-negative BCE only (`λ = 0`, no listwise CE).
4. **`Symmetric L2` (Exploratory, 1 seed: `0`):** Replaces one-sided hinge with `(m_dist − sg(m_gt))²` to test the semantic superlative degradation prediction.
5. **Zero-shot `tight_unary` & `dual_view` (Prompt-Matched Baselines):** Re-evaluated using the **exact referring-expression prompt** used for LoRA training (never importing Phase 1's noun-phrase `+15.9 pp` number directly).
6. **`Qwen3-VL-2B` Direct Coordinate Grounding (Mandatory Reference):** Evaluated via Top-1 accuracy at `IoU ≥ 0.50` (since coordinate decoding does not output per-box scores).

---

## 3. Data Hygiene & OOD Evaluation Suites

- **Training Split:** Multi-instance referring expressions (`≥ 2` same-class instances in image) from `RefCOCOg-train` (`n_train = 2,400` pools).
- **Strict Image-ID Deduplication (Zero Train/Eval Overlap):** Before training begins, every COCO `image_id` appearing in `RefCOCO+` val/test, `RefCOCOg` val/test, or `Ref-L4` is programmatically stripped from `RefCOCOg-train` and asserted disjoint (`0` overlap).
- **OOD Evaluation 1 — V\*Bench Causal Leakage & Ranking Audit (`n_pos = 323` GT boxes + `n_neg = 609` disjoint wrong boxes):**
  - Positive set uses all `323` Session 3 V\*Bench GT boxes (not the 23-box Session 6 subset).
  - Measures: (a) **operating-point-matched pure leakage `dist − gt` at matched TPR** (each arm selects threshold `τ` achieving the exact same TPR as zero-shot `dual_view` on the 323 GT boxes, eliminating Trap #1 operating-point shift), (b) blur-artifact control `orig − dist` at matched TPR, (c) `ROC-AUC`, and (d) `TPR@5%FPR`.
- **OOD Evaluation 2 — Multi-Instance Out-of-Domain Ranking (`Ref-L4` Objects365 subset + `RefCOCO+` multi-instance):**
  - Measures `ROC-AUC`, `TPR@5%FPR`, and Top-1 selection accuracy (`IoU ≥ 0.50` vs `Qwen3-VL-2B` direct grounding).
  - Superlative/ordinal queries (`tallest`, `leftmost`, `rightmost`, `largest`, `first`, etc.) are tagged separately to test `CMI-LoRA` vs `Symmetric L2`.

---

## 4. Single Primary Hypothesis & Pass/Kill Rule
- **Single Primary Comparison (No Multiple-Testing Double-Dip):**
  - Across the 3 seeds (`0, 1, 2`), **`CMI-LoRA` vs `Rank-only (listwise CE, λ = 0)`** on **V\*Bench OOD object-specific causal leakage (`dist − gt`) evaluated at matched TPR** (`image-clustered paired bootstrap 95% CI`).
  - **Pass Criterion:** Seed-averaged `CMI-LoRA` reduces matched-TPR `dist − gt` below `Rank-only` with image-clustered `95% CI` strictly `< 0` (upper bound `< 0.000`) while maintaining non-inferior `ROC-AUC` (within `-0.010` of `Rank-only`).
  - **Secondary / Descriptive:** `Ref-L4` / `RefCOCO+` OOD AUC, `TPR@5%FPR`, Top-1 accuracy vs direct coordinate grounding, and `Symmetric L2` vs `CMI-LoRA` on superlative queries.
  - **Kill Rule:** If the primary comparison fails (CI overlaps `0` or `CMI-LoRA` ties `Rank-only`), log the null result verbatim, do not claim a new method, and treat Phase 2 strictly as a documented mitigation attempt attached to Phase 1.

---

## 5. Archival & Reproducibility Policy
Every run must persist full per-sample / per-box JSONL logs, training-step diagnostics (`m_dist`, `m_gt`, `hinge_active_frac`), summary JSON, and `checksums.sha256` into `results/phase2_cmi/` before terminating the GPU session.
