# HARI-AAG: Attention-Arbitrated Grounding for High-Resolution VQA

Training-free cross-model high-resolution visual reasoning framework built on **`Qwen3-VL-2B-Instruct`** + **`Florence-2-base`** (~4.5–6 GB VRAM FP16), runnable directly on **Kaggle T4×2** or **Colab L4**.

## Core Idea (1 Unified Principle)

External tiled grounders (`Florence-2`) localize tiny objects accurately but are blind to global question context; small VLMs (`Qwen3-VL-2B`) understand question context on 0.5 MP views but lose sub-0.1% objects. **HARI-AAG** couples both without training:

1. **Batched Full-Pool Multi-Box Grounding** (`src/grounder.py`): Runs `Florence-2-base` on Global + batched 2×2 overlapping tiles (`ov=0.15`), removes `[:1]` truncation, and deduplicates via NMS.
2. **FP32 Question-Conditioned Logit-Margin Verifier** (`src/verifier.py`): Scores candidate crops in batches via uncompressed FP32 log-odds margin $m_{\text{loc}}(b) = z_{\text{Yes}}^{\text{fp32}}(b, Q) - z_{\text{No}}^{\text{fp32}}(b, Q)$ to prevent FP16 quantization false ties and block **Crop Poisoning** ($\max m_{\text{loc}} < \tau \to \text{fallback native}$).
3. **Lazy Causal-Safe Relative Attention Arbitration** (`src/attention.py`): Triggered **only** when $\ge 2$ verified candidates fall within the log-odds tie band $\delta$ (never vetoes ultra-small objects; bypassed automatically for counting/plural/same-class comparison queries). Uses a repeated referring-span prompt (`{Q}\nFocus target: {referring_span}`) to solve causal masking and extracts exact QK-norm + Interleaved M-RoPE + GQA full-row softmax relative attention at calibrated layer(s) (<15 MB extra VRAM).
4. **Effective-Resolution Cross Guard** (`src/pipeline.py`): Uses compact union crops when `union_area <= 0.31`, and routes oversized `cross` unions according to the 2×3 diagnostic policy.

---

## Repository Structure

```text
HARI-AAG/
├── configs/
│   └── default.yaml              # Budgets, thresholds (calibrate on Visual CoT train only)
├── src/
│   ├── __init__.py
│   ├── utils.py                  # BBox math, NMS, IoU, bootstrap CI, McNemar exact
│   ├── prompts.py                # Target/span extraction, counting/plural guard, prompts
│   ├── datasets.py               # V*Bench, HR-Bench 4K/8K (4 cycles), Visual CoT (train/test)
│   ├── models.py                 # Qwen3-VL-2B & Florence-2-base FP16/BF16 wrappers
│   ├── grounder.py               # Batched Full-Pool Florence-2 (no [:1]) + NMS
│   ├── verifier.py               # Batched FP32 Question-Conditioned Logit-Margin verifier
│   ├── attention.py              # Causal-safe repeated-span relative attention hook
│   └── pipeline.py               # Full ablation ladder + ActiveScope-2B baseline
├── scripts/
│   ├── run_gates.py              # 3 Mandatory Go/No-Go diagnostic gates + cross check
│   ├── calibrate_viscot.py       # Strict Visual CoT train-only calibration (tau, delta, layers)
│   ├── run_eval.py               # Resumable evaluation + ablation summary CSV
│   └── run_parallel_t4x2.py      # Kaggle T4x2 2-GPU data-parallel launcher (~2x faster)
├── notebooks/
│   └── kaggle_runner.ipynb       # Ready-to-run Kaggle T4x2 / Colab L4 notebook
├── tests/
│   └── test_core.py              # Local CPU unit tests (no GPU/weights needed)
├── results/                      # Summary CSV/JSON outputs
├── requirements.txt
└── .gitignore
```

---

## Push to GitHub (from Windows)

```powershell
cd D:\Research\HARI-AAG
git init
git add .
git commit -m "Initial HARI-AAG repository"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/HARI-AAG.git
git push -u origin main
```

---

## Quickstart on Kaggle T4×2 (or Colab L4)

Open a new Kaggle Notebook (**Accelerator: GPU T4 x2**, **Internet: On**) and run:

```python
# Cell 1: Clone & install
!git clone https://github.com/<YOUR_USERNAME>/HARI-AAG.git
%cd HARI-AAG
!pip install -q -U -r requirements.txt
!python tests/test_core.py
```

```python
# Cell 2: Run the 3 Mandatory Go/No-Go Diagnostic Gates first
!python scripts/run_gates.py --config configs/default.yaml --benchmarks vstar hr4k --cycles 0 1 2 3
```

```python
# Cell 3: Run full ablation ladder in parallel across both T4 GPUs (~2x speedup)
!python scripts/run_parallel_t4x2.py \
    --config configs/default.yaml \
    --benchmark vstar \
    --method all \
    --num-gpus 2
```

For **Colab L4 (1×24GB)**, change `dtype: "bfloat16"` in `configs/default.yaml` and run `scripts/run_eval.py` directly (or `--num-gpus 1`).

### Optional: Leak-Free Calibration on Visual CoT `train` Split

```bash
python scripts/calibrate_viscot.py \
    --config configs/default.yaml \
    --viscot-train-json ./data/viscot/viscot_363k.json \
    --image-root ./data/viscot/images \
    --max-samples 500 \
    --out-config configs/calibrated.yaml
```

Then pass `--config configs/calibrated.yaml` to `scripts/run_eval.py` or `scripts/run_parallel_t4x2.py`.
