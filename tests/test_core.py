"""CPU unit tests verifying geometry, prompts, FP32 margins, causal-safe attention hook, and stats."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.prompts import (
    causal_safe_attention_prompt,
    extract_referring_span,
    is_multi_instance_question,
    parse_target_phrases,
)
from src.utils import (
    box_area_ratio,
    expand_box,
    iou,
    mcnemar_exact,
    nms_boxes,
    roi_metrics,
    shard_list,
    union_box,
)


def _find_tie_set_local(scored_candidates, tau_margin=0.0, delta_tie=1.5):
    if HAS_TORCH:
        from src.verifier import find_tie_set

        return find_tie_set(scored_candidates, tau_margin=tau_margin, delta_tie=delta_tie)
    passed = [c for c in scored_candidates if c["m_loc"] >= tau_margin]
    if not passed:
        return [], []
    top_m = passed[0]["m_loc"]
    return passed, [c for c in passed if (top_m - c["m_loc"]) <= delta_tie]


def test_geometry_and_nms() -> None:
    b1 = [100.0, 100.0, 200.0, 200.0]
    b2 = [105.0, 105.0, 198.0, 198.0]  # high overlap with b1
    b3 = [500.0, 500.0, 600.0, 600.0]  # distinct
    assert iou(b1, b2) > 0.7
    assert iou(b1, b3) == 0.0

    kept = nms_boxes(
        [{"box": b1, "s": 0.9}, {"box": b2, "s": 0.8}, {"box": b3, "s": 0.7}],
        iou_thresh=0.7,
        score_key="s",
    )
    assert len(kept) == 2
    assert kept[0]["box"] == b1 and kept[1]["box"] == b3

    ub = union_box([b1, b3], w=1000, h=1000, margin=0.0, min_pad=0.0)
    assert ub == [100.0, 100.0, 600.0, 600.0]
    assert math.isclose(box_area_ratio(ub, 1000, 1000), 0.25)

    eb = expand_box([0.0, 0.0, 10.0, 10.0], w=100, h=100, margin=0.1, min_pad=24.0)
    assert eb == [0.0, 0.0, 34.0, 34.0]

    m = roi_metrics([[10, 10, 50, 50]], [[10, 10, 40, 40]], (100, 100))
    assert m["gt_hit"] == 1.0 and math.isclose(m["gt_cover"], 1.0)


def test_prompts_and_multi_instance_guard() -> None:
    assert parse_target_phrases("red car, white bench, color", max_phrases=3) == [
        "red car",
        "white bench",
    ]
    assert is_multi_instance_question("How many cars are parked on the street?", ["car"])
    assert is_multi_instance_question("Do both flags have the same color?", ["flag"])
    assert is_multi_instance_question("What color are the umbrellas?", ["umbrellas"])
    assert not is_multi_instance_question("What is the material of the glove?", ["glove"])
    assert not is_multi_instance_question("What color is the bus?", ["bus"])

    span = extract_referring_span(
        "What is the number on the sign above the entrance?", "sign"
    )
    assert "sign" in span.lower() and "entrance" in span.lower()

    full_p, suffix = causal_safe_attention_prompt(
        "What does the top post-it say?", "the top post-it"
    )
    assert full_p.endswith("Focus target: the top post-it")
    assert suffix == "the top post-it"


def test_tie_set_and_fp32_margin() -> None:
    # Verify FP32 log-odds tie band separates scores that FP16 softmax would squash to 1.0
    cands = [
        {"box": [0, 0, 10, 10], "m_loc": 10.5, "p_yes": 0.99997},
        {"box": [20, 20, 30, 30], "m_loc": 9.8, "p_yes": 0.99994},  # within delta=1.5
        {"box": [40, 40, 50, 50], "m_loc": 6.0, "p_yes": 0.9975},   # outside delta=1.5!
        {"box": [60, 60, 70, 70], "m_loc": -1.2, "p_yes": 0.23},    # below tau=0.0
    ]
    passed, ties = _find_tie_set_local(cands, tau_margin=0.0, delta_tie=1.5)
    assert len(passed) == 3
    assert len(ties) == 2


def test_causal_attention_hook_exact_math() -> None:
    if not HAS_TORCH:
        print("[SKIP] torch not installed locally; attention hook test runs on Kaggle/Colab.")
        return

    from src.attention import compute_query_rows_attention, find_subsequence_last

    class MockRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
            return x * norm * self.weight

    class MockQwen3VLAttention(nn.Module):
        def __init__(self, hidden_size: int = 32, num_q_heads: int = 4, num_kv_heads: int = 2) -> None:
            super().__init__()
            self.head_dim = hidden_size // num_q_heads
            self.num_heads = num_q_heads
            self.scaling = 1.0 / math.sqrt(self.head_dim)
            self.q_proj = nn.Linear(hidden_size, num_q_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
            self.q_norm = MockRMSNorm(self.head_dim)
            self.k_norm = MockRMSNorm(self.head_dim)

    torch.manual_seed(42)
    bsz, seq_len, dim = 1, 20, 32
    attn = MockQwen3VLAttention(hidden_size=dim, num_q_heads=4, num_kv_heads=2)
    hs = torch.randn(bsz, seq_len, dim)
    cos = torch.ones(bsz, seq_len, attn.head_dim)
    sin = torch.zeros(bsz, seq_len, attn.head_dim)

    vis_mask = torch.zeros(seq_len, dtype=torch.bool)
    vis_mask[2:11] = True
    query_indices = [17, 18, 19]

    vis_attn = compute_query_rows_attention(attn, hs, (cos, sin), query_indices, vis_mask)
    assert vis_attn.shape == (9,)
    assert torch.all(vis_attn >= 0.0)
    assert float(vis_attn.sum()) <= 1.0 + 1e-5

    # Causal check: modifying a FUTURE token (index 19) must NOT change query row 17's attention
    hs_perturbed = hs.clone()
    hs_perturbed[:, 19, :] += 100.0
    vis_17_a = compute_query_rows_attention(attn, hs, (cos, sin), [17], vis_mask)
    vis_17_b = compute_query_rows_attention(attn, hs_perturbed, (cos, sin), [17], vis_mask)
    assert torch.allclose(vis_17_a, vis_17_b, atol=1e-6)

    assert find_subsequence_last([1, 5, 6, 2, 5, 6, 3], [5, 6]) == [4, 5]


def test_mcnemar_and_sharding() -> None:
    # Matches Cell 38 example: 32/45 before -> 27/45 after (5 poisoned, 0 helped)
    before = [1] * 32 + [0] * 13
    after = [1] * 27 + [0] * 5 + [0] * 13
    res = mcnemar_exact(before, after)
    assert res["n_poison"] == 5 and res["n_help"] == 0
    assert abs(res["p_value"] - 0.0625) < 1e-6

    s0 = shard_list(list(range(10)), 0, 2)
    s1 = shard_list(list(range(10)), 1, 2)
    assert sorted(s0 + s1) == list(range(10))
    assert len(s0) == 5 and len(s1) == 5


def test_notebook_json_valid() -> None:
    nb_path = ROOT / "notebooks" / "kaggle_runner.ipynb"
    nb = json.load(open(nb_path, "r", encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 5


if __name__ == "__main__":
    test_geometry_and_nms()
    test_prompts_and_multi_instance_guard()
    test_tie_set_and_fp32_margin()
    test_causal_attention_hook_exact_math()
    test_mcnemar_and_sharding()
    test_notebook_json_valid()
    print("ALL UNIT TESTS PASSED!")
