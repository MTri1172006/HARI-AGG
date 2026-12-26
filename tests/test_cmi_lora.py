from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cmi_data import (
    assert_disjoint_splits,
    build_counterfactual_views,
    filter_disjoint_train_records,
    is_superlative_or_ordinal,
    pick_real_object_distractor,
)
from src.cmi_loss import (
    matched_tpr_cluster_leakage,
    parse_qwen_bbox_output,
    tpr_at_fpr,
    write_checksums,
)


def test_superlative_tagger_and_disjoint_filter() -> None:
    assert is_superlative_or_ordinal("the tallest man on the far left")
    assert is_superlative_or_ordinal("the second car from the right")
    assert is_superlative_or_ordinal("person standing next to the white van")
    assert not is_superlative_or_ordinal("red coffee mug")

    train = [{"image_id": 1}, {"image_id": 2}, {"image_id": 3}]
    eval_a = [{"image_id": 2}, {"image_id": 9}]
    kept, removed = filter_disjoint_train_records(train, [r["image_id"] for r in eval_a])
    assert removed == 1
    assert [r["image_id"] for r in kept] == [1, 3]
    assert_disjoint_splits(kept, [eval_a])

    failed = False
    try:
        assert_disjoint_splits(train, [eval_a])
    except ValueError:
        failed = True
    assert failed


def test_real_object_distractor_and_counterfactual_views() -> None:
    img = Image.new("RGB", (400, 400), color=(80, 120, 160))
    gt = [20.0, 20.0, 80.0, 80.0]
    cand = [200.0, 200.0, 260.0, 260.0]
    objs = [
        [25.0, 25.0, 75.0, 75.0],
        [205.0, 205.0, 255.0, 255.0],
        [280.0, 20.0, 350.0, 90.0],
        [10.0, 250.0, 190.0, 390.0],
    ]
    picked = pick_real_object_distractor(cand, [gt], objs, target_area_ratio=0.0225, w=400, h=400)
    assert picked == [280.0, 20.0, 350.0, 90.0]

    cf = build_counterfactual_views(img, cand, [gt], picked)
    assert abs(cf["gt_mask_ratio"] - cf["dist_mask_ratio"]) < 0.015


def test_matched_tpr_shift_invariance_and_bbox_parser() -> None:
    rng = np.random.default_rng(7)
    pos = rng.normal(2.5, 1.0, size=100)
    neg_gt = rng.normal(-1.5, 1.0, size=120)
    neg_dist = neg_gt + 0.9
    img_ids = [f"img_{i % 30}" for i in range(120)]

    r1 = matched_tpr_cluster_leakage(pos, neg_dist, neg_gt, img_ids, target_tpr=0.85, n_boot=500, seed=0)
    r2 = matched_tpr_cluster_leakage(
        pos - 5.0, neg_dist - 5.0, neg_gt - 5.0, img_ids, target_tpr=0.85, n_boot=500, seed=0
    )
    assert abs(r1["cluster_delta"] - r2["cluster_delta"]) < 1e-6
    assert r1["cluster_delta"] > 0.0

    rk = tpr_at_fpr(pos, neg_dist, target_fpr=0.05)
    assert 0.5 < rk["auc"] <= 1.0

    assert parse_qwen_bbox_output("[100, 200, 500, 800]", 1000, 500) == [100.0, 100.0, 500.0, 400.0]
    assert parse_qwen_bbox_output("bad output", 1000, 500) is None

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "a.txt").write_text("hello", encoding="utf-8")
        ck = write_checksums(p, ["a.txt"])
        assert "a.txt" in ck.read_text(encoding="utf-8")


def test_torch_losses_and_stop_grad() -> None:
    if not HAS_TORCH:
        print("[SKIP] torch not installed locally.")
        return

    from src.cmi_loss import causal_monotonicity_hinge, compute_arm_loss, listwise_ce_loss, symmetric_invariance_l2

    pool = torch.tensor([2.0, 0.5, -1.0], requires_grad=True)
    l1 = listwise_ce_loss(pool, 0)
    l2 = listwise_ce_loss(pool - 4.2, 0)
    assert math.isclose(float(l1.item()), float(l2.item()), rel_tol=1e-5)

    # Valid comparative negative evidence (m_dist < m_gt): one-sided hinge must be 0, L2 > 0.
    md_ok = torch.tensor([-2.5], requires_grad=True)
    mg_ok = torch.tensor([-0.5], requires_grad=True)
    h_ok, act_ok, _ = causal_monotonicity_hinge(md_ok, mg_ok, use_stop_grad=True)
    l2_ok, _, _ = symmetric_invariance_l2(md_ok, mg_ok, use_stop_grad=True)
    assert float(h_ok.item()) == 0.0 and act_ok == 0.0
    assert float(l2_ok.item()) > 0.0

    # Leakage case (m_dist > m_gt): stop_grad zeroes grad on m_gt and pushes m_dist down.
    md_lk = torch.tensor([1.2], requires_grad=True)
    mg_lk = torch.tensor([-0.8], requires_grad=True)
    h_lk, act_lk, _ = causal_monotonicity_hinge(md_lk, mg_lk, use_stop_grad=True)
    h_lk.backward()
    assert act_lk == 1.0
    assert md_lk.grad is not None and float(md_lk.grad.item()) > 0.0
    assert mg_lk.grad is None

    # Shift invariance of hinge loss
    h_shift, _, _ = causal_monotonicity_hinge(md_lk.detach() - 7.0, mg_lk.detach() - 7.0)
    assert math.isclose(float(h_lk.item()), float(h_shift.item()), rel_tol=1e-5)

    for arm in ("bce_only", "rank_only", "cmi_hinge", "cmi_l2"):
        loss, st = compute_arm_loss(
            arm,
            torch.tensor([1.5, 0.2, -0.4], requires_grad=True),
            0,
            m_dist=torch.tensor([0.8], requires_grad=True),
            m_gt=torch.tensor([-0.3], requires_grad=True),
        )
        assert math.isfinite(float(loss.item()))
        assert "loss_total" in st


if __name__ == "__main__":
    test_superlative_tagger_and_disjoint_filter()
    test_real_object_distractor_and_counterfactual_views()
    test_matched_tpr_shift_invariance_and_bbox_parser()
    test_torch_losses_and_stop_grad()
    print("ALL CMI-LORA UNIT TESTS PASSED!")
