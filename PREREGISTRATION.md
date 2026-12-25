# Preregistration: Frozen Evaluation on MME-RealWorld-Lite (Held-Out) and HR-Bench 8K (Resolution Stress Test)

- **Timestamp:** `2026-12-25` (committed prior to downloading/running inference on `MME-RealWorld-Lite` images or `HR-Bench 8K`)
- **Frozen Evaluation Code Commit:** `40bfaa41e4a35933097b2b6cfc44a1e6ce58cec3`
- **Repository:** `https://github.com/MTri1172006/HARI-AGG`
- **Preregistered Sample Manifest:** `prereg_mme_500_ids.json`

---

## 1. Transparent Disclosure of Prior Data Exposure
- **Dev / Exploratory datasets already inspected:** `V*Bench` (`n = 191`) and `HR-Bench 4K` (`200 qids × 4 cycles = 800 rows`).
  - All design decisions (`HARI v3` adaptive `3×3` fallback escalation, keeping tight-crop unary verification due to causal Dual-View Context Leakage, retaining `union` over `crops_text_coords`) were made after inspecting `V*Bench` and `HR-Bench 4K`.
  - Therefore, `V*Bench` (`HARI v3`: `89.01%` on `2B`, `90.58%` on `4B`) is explicitly reported as a **dev** result.
- **Role of `HR-Bench 8K`:** Because `HR-Bench 4K` was cropped from the exact same `HR-Bench 8K` source images and shares the same 200 questions (`arXiv:2408.15556`), **`HR-Bench 8K` is NOT a held-out test set**; it is explicitly designated as a **Resolution Stress Test** (4× more source pixels under the same `3.4 MP` native budget).
- **Role of `MME-RealWorld-Lite`:** **True held-out test set.** Zero images, questions, options, or answers were viewed prior to committing this document and `prereg_mme_500_ids.json`.
- **Reconciliation of Session 2 vs. Session 4 HR-4K `v2_union` token counts:** Session 2 logged unconditional `tok_union = 1286.4` (averaged over all 800 rows even when untrusted), whereas Session 4 logged true routed `tok_v2_union = 1515.8` (charging `tok_native = 3251.3` on the `12.5%` fallback rows: `0.875 × 1268 + 0.125 × 3251 ≈ 1516`). All efficiency ratios (`v3_union` = `1384.9` tok vs `native` = `3251.3` tok, `2.35×` fewer visual tokens) use true routed token counts.

---

## 2. Frozen Models, Prompts, Hyperparameters, and Geometry Rules
- **Backbones:** `Qwen/Qwen3-VL-2B-Instruct` (`float16`) and `Qwen/Qwen3-VL-4B-Instruct` (`float16`), paired with `florence-community/Florence-2-base` (`float16`, `num_beams=3`, `max_new_tokens=128`).
- **Deterministic Seed:** `seed = 0` (`configs/default.yaml`).
- **Visual Budgets (`tok_pixels = 1024`):**
  - `global_low = 512` tokens (`~0.5 MP`)
  - `roi_zoom = 1024` tokens (`~1.0 MP`, `min_crop_pixels = 224×224`)
  - `native = 3400` tokens (`~3.4 MP`)
  - `verify_crop = 256` tokens (`min_verify_pixels = 224×224`)
- **Grounding & Verification Thresholds (`HARI v2` and `HARI v3`):**
  - `HARI v2`: Global Florence-2 (`[:1]`) with `early_stop_p = 0.99`; otherwise `2×2` overlapping tiles (`overlap = 0.15`, `[:1]` per tile); `expand_margin = 0.10`, `min_pad_px = 24.0`, `max_box_area_ratio = 0.50`, `nms_iou_thresh = 0.70`; tight-crop unary verification (`"Is there a {phrase} clearly visible in this image? Answer Yes or No."`, FP32 logit margin `z_Yes - z_No`, `p_yes = sigmoid(m)`, `trust_th = 0.50`). Untrusted queries fall back to `native`.
  - `HARI v3`: Identical to `HARI v2` on trusted queries; ONLY when `HARI v2` falls back (`trust == False`), escalates to `3×3` overlapping tiles (`k = 3`, `overlap = 0.15`, all boxes per tile, NMS `0.70`, `max_keep = 12`) scored with the exact same tight-crop unary verifier (`trust_th = 0.50`). If all phrases pass, answers with `roi_union`; otherwise retains `native`.
- **Cropping Convention:** `crop_safe()` in `src/utils.py` uses `int(round(coord))` clipped to image bounds `[0, w]` / `[0, h]` with minimum 1 px extent.
- **MCQ Scoring:** Single-token FP32 softmax over `"ABCDEF"[:num_options]` (`A–E` for 5-choice MME-RealWorld-Lite, `A–D` for 4-choice HR-Bench 8K), stripping any leading `(A)`..`(F)` prefix cleanly in the loader.

---

## 3. Held-Out Sample Selection (`MME-RealWorld-Lite`)
- **Dataset & Pinned Revision:** `yifanzhang114/MME-RealWorld-Lite`, HF commit SHA `0e378f64aea87bb2c30dae8bc600f99fae966711`, JSON member `data/MME-RealWorld-Lite.json`.
- **Sampling Rule:** All `Task == "Perception"` records (`1,169` items across all 5 domains and all 26 Perception categories; zero task cherry-picking). Proportional stratified sampling to **`n = 500` items** across **456 unique images** using `random.Random(0)` (`prereg_mme_500_ids.json`).
  - Domain totals: `Autonomous_Driving` (154), `Monitoring` (135), `OCR with Complex Context` (105), `Remote Sensing` (64), `Diagram and Table` (42).
  - Power rationale: At `n = 500`, a `+6.5 pp` effect with ~28% discordance yields ~80% power (vs. ~50% at `n = 250`).

---

## 4. Endpoints and Falsifiable Predictions

### Primary Endpoint (Single Primary Test)
- **Endpoint P1:** On **`MME-RealWorld-Lite` (`n = 500`, `456` unique images)** with **`Qwen3-VL-2B-Instruct`**, `v3_union − native` accuracy evaluated via **image-clustered paired bootstrap 95% CI** (`cluster_ids = image_id`, `5,000` resamples, `seed = 0`).
  - **Success criterion:** Lower bound of 95% image-clustered CI `> 0.000`. (Exact McNemar reported as descriptive only due to multi-question images.)
  - **Explicitly acknowledged risk:** `MME-RealWorld-Lite` images average `~2,836 × 1,566` (`~4.4 MP`), so `native` (`3.4 MP`) barely downscales; chart/table, remote sensing, and counting categories may also challenge single-object grounding. If P1 fails, it will be reported verbatim.

### Secondary & Resolution-Stress Endpoints (Falsifiable)
- **Endpoint S1 (`MME-RealWorld-Lite`, `Qwen3-VL-4B-Instruct`):** Non-inferiority of `v3_union` vs `native` within a **`-3.0 pp` margin** (`95% image-clustered CI lower bound > -0.030`) alongside **`<= 0.50×` mean routed visual tokens** (`mean_tok_v3 / mean_tok_native <= 0.50`).
- **Endpoint S2 (`HR-Bench 8K` Resolution Stress Test, `200 qids × 4 cycles = 800 rows`, `2B` and `4B`):**
  - `S2a`: `v3_union − native` > 0 (`95% qid-clustered bootstrap CI lower bound > 0.000`) on `2B` and `4B`.
  - `S2b`: Resolution-stress shift `Δ8K > Δ4K` (`Δ = v3_union − native`, compared against Session 4 `Δ4K = +6.50 pp [2B]` and `+0.63 pp [4B]`; note Session 4 per-`qid` rows were not persisted to git, so `Δ8K − Δ4K` is computed via independent `qid`-level comparison while full `per_qid_compact` arrays are saved for 8K).
  - **Explicitly acknowledged risk:** At 8K, Florence-2 downscales each `2×2` tile to `768×768`, so grounder recall may degrade alongside `native`.

### Descriptive-Only Analyses
- `v3_union` vs `v2_union` across `MME-RealWorld-Lite` domains and `HR-Bench 8K` splits.
- `v2_coords` vs `v2_union` on `HR-Bench 8K` (`single` and `cross`) and `single/cross` interaction CI.
- Per-domain accuracy and fallback recovery rates across the 5 `MME-RealWorld-Lite` domains.

---

## 5. Execution Order, Synthetic Smoke Test, and Deviation Policy
1. **Synthetic Smoke Test First:** Run `--task synthetic_smoke` on a synthetic `7680 × 4320` RGB image and synthetic 5-choice MCQ (`A–E`) for both `2B` and `4B` to verify VRAM and 5-choice softmax without touching any real test sample.
2. **Execution Order:** Run **`MME-RealWorld-Lite` (`n = 500`, `2B` then `4B`) FIRST**, then **`HR-Bench 8K` (`2B` then `4B`) SECOND**.
3. **Rerun & Deviation Policy:** Reruns are permitted **strictly** for hardware crashes, CUDA OOM, or network/IO failures without changing any model, prompt, or threshold. If an unexpected dataset formatting/parsing error occurs during real evaluation, only the parser may be patched and every change must be logged under a `## Deviations` section appended below.

---

## Deviations
1. **2026-12-25 (`HR-Bench 8K` host-RAM OOM fix, IO-only):** During Session 5B startup on Kaggle T4×2, both `2B` workers received Linux OOM `SIGKILL (-9)` because `load_hrbench()` called `pd.read_parquet("hr_bench_8k.parquet")` (full ~3.5 GB compressed / ~10+ GB decoded base64 image column) simultaneously in the parent process and both GPU workers. Patched `load_hrbench()` in `src/datasets.py` to cache lightweight metadata in `meta.json` and stream the `image` column via `pyarrow.parquet.ParquetFile.iter_batches(batch_size=8)` only when JPEGs are missing. Zero changes to models, prompts, thresholds, sample IDs, image decoding, or scoring. `MME-RealWorld-Lite` (`n = 500`, `2B` and `4B`) completed with **zero deviations** under commit `40bfaa41e4a35933097b2b6cfc44a1e6ce58cec3`.
