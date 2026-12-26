from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(r"D:\Research\HARI-AAG")
RES = ROOT / "results"
FIG_DIR = ROOT / "slides" / "figures"
PREV_DIR = ROOT / "slides" / "preview"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#13293D"
TEAL = "#0D7377"
LIGHT_TEAL = "#329D9C"
CORAL = "#C84B31"
AMBER = "#D9822B"
SLATE = "#64748B"
LIGHT_GRAY = "#CBD5E1"
BG_SOFT = "#F8FAFC"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(PREV_DIR / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def make_fig1_causal_4arm() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.75), gridspec_kw={"wspace": 0.14})
    arms = [
        ("1. tight", "Chỉ vùng crop sai\n(IoU = 0 với GT)", False, None, SLATE),
        ("2. dual_gt_mask", "Khung đỏ + làm mờ GT\n(0.352% diện tích ảnh)", True, "gt", TEAL),
        ("3. dual_dist_mask", "Khung đỏ + mờ vật khác\n(0.356% diện tích, giữ GT)", True, "dist", AMBER),
        ("4. dual_orig", "Ảnh toàn cục khung đỏ\nnguyên bản (giữ GT)", True, "orig", CORAL),
    ]

    for ax, (title, sub, has_global, mode, color) in zip(axes, arms):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7.2)
        ax.axis("off")

        card = mpatches.FancyBboxPatch(
            (0.15, 0.15), 9.7, 6.9, boxstyle="round,pad=0.15,rounding_size=0.3",
            facecolor=BG_SOFT, edgecolor=color, linewidth=1.6
        )
        ax.add_patch(card)
        ax.text(5.0, 6.55, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=color)

        if has_global:
            # Global image box (left)
            gbox = mpatches.FancyBboxPatch(
                (0.55, 2.25), 5.3, 3.65, boxstyle="round,pad=0.04,rounding_size=0.15",
                facecolor="#E2E8F0", edgecolor="#94A3B8", linewidth=1.0
            )
            ax.add_patch(gbox)
            ax.text(3.2, 5.65, "Global (0.5 MP)", ha="center", va="center", fontsize=7.5, color="#334155")

            # Wrong candidate red box
            rbox = mpatches.Rectangle((0.95, 2.65), 1.65, 1.55, facecolor="#CBD5E1", edgecolor="#DC2626", linewidth=1.8)
            ax.add_patch(rbox)
            ax.text(1.77, 3.42, "Wrong\ncand", ha="center", va="center", fontsize=6.6, color="#991B1B", fontweight="bold")

            # GT object (top-right of global)
            if mode == "gt":
                gt_patch = mpatches.Rectangle((3.95, 4.10), 1.65, 1.05, facecolor="#94A3B8", edgecolor="#475569", linestyle="--", linewidth=1.2)
                ax.add_patch(gt_patch)
                ax.text(4.77, 4.62, "GT\nBLUR", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
            else:
                gt_patch = mpatches.Rectangle((3.95, 4.10), 1.65, 1.05, facecolor="#0D9488", edgecolor="#115E59", linewidth=1.2)
                ax.add_patch(gt_patch)
                ax.text(4.77, 4.62, "GT\nvisible", ha="center", va="center", fontsize=5.9, color="white", fontweight="bold")

            # Distractor object (bottom-right of global)
            if mode == "dist":
                d_patch = mpatches.Rectangle((3.95, 2.50), 1.65, 1.05, facecolor="#94A3B8", edgecolor="#475569", linestyle="--", linewidth=1.2)
                ax.add_patch(d_patch)
                ax.text(4.77, 3.02, "Dist\nBLUR", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
            else:
                d_patch = mpatches.Rectangle((3.95, 2.50), 1.65, 1.05, facecolor="#94A3B8", alpha=0.45, edgecolor="#64748B", linewidth=0.9)
                ax.add_patch(d_patch)
                ax.text(4.77, 3.02, "Other", ha="center", va="center", fontsize=6.0, color="#334155")

            # Zoomed candidate crop (right)
            cbox = mpatches.FancyBboxPatch(
                (6.25, 2.55), 3.30, 3.05, boxstyle="round,pad=0.04,rounding_size=0.15",
                facecolor="#CBD5E1", edgecolor="#475569", linewidth=1.1
            )
            ax.add_patch(cbox)
            ax.text(7.90, 4.07, "Zoomed\nWrong Crop\n(giống 100%)", ha="center", va="center", fontsize=6.3, color="#1E293B", fontweight="bold")
            ax.annotate("", xy=(6.20, 3.85), xytext=(2.65, 3.45), arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1))
        else:
            cbox = mpatches.FancyBboxPatch(
                (1.15, 2.45), 7.70, 3.30, boxstyle="round,pad=0.04,rounding_size=0.15",
                facecolor="#CBD5E1", edgecolor="#475569", linewidth=1.2
            )
            ax.add_patch(cbox)
            ax.text(5.0, 4.10, "Zoomed Wrong Crop\n(256 tok, không có ảnh toàn cục)", ha="center", va="center", fontsize=7.0, color="#1E293B", fontweight="bold")

        ax.text(5.0, 1.18, sub, ha="center", va="center", fontsize=7.8, color="#334155")

    save_fig(fig, "fig1_causal_4arm")


def make_fig2_cross_family_fpr() -> None:
    files = [
        ("Qwen3-VL\n2B", RES / "session4_qwen3_2b_distractor_ctrl_summary.json", "s4"),
        ("Qwen3-VL\n4B", RES / "session4_qwen3_4b_distractor_ctrl_summary.json", "s4"),
        ("SmolVLM2\n2.2B*", RES / "session6_smolvlm2_2b_distractor_ctrl_summary.json", "s6"),
        ("InternVL3\n2B", RES / "session6_internvl3_2b_distractor_ctrl_summary.json", "s6"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.65), sharey=True, gridspec_kw={"wspace": 0.12})
    prompts = [("unary", "Prompt Unary (\"Is there a {obj}?\")"), ("mloc", "Prompt Question-Conditioned (m_loc)")]
    arm_labels = ["tight", "dual_gt_mask", "dual_dist_mask", "dual_orig"]
    arm_colors = [SLATE, TEAL, AMBER, CORAL]

    for ax, (pr, title) in zip(axes, prompts):
        vals = {k: [] for k in arm_labels}
        deltas = []
        sigs = []
        names = []
        for label, fp, kind in files:
            d = json.loads(fp.read_text(encoding="utf-8"))[pr]
            names.append(label)
            if kind == "s4":
                vals["tight"].append(d["box_fpr_tight"] * 100)
                vals["dual_gt_mask"].append(d["box_fpr_dual_gt_mask"] * 100)
                vals["dual_dist_mask"].append(d["box_fpr_dual_distractor_mask"] * 100)
                vals["dual_orig"].append(d["box_fpr_dual_orig"] * 100)
                pure = d["distractor_mask_minus_gt_mask"]
            else:
                vals["tight"].append(d["fpr_tight"] * 100)
                vals["dual_gt_mask"].append(d["fpr_dual_gt_mask"] * 100)
                vals["dual_dist_mask"].append(d["fpr_dual_dist_mask"] * 100)
                vals["dual_orig"].append(d["fpr_dual_orig"] * 100)
                pure = d["pure_gt_leakage_dist_mask_minus_gt_mask"]
            deltas.append(pure["image_clustered_delta_fpr"] * 100)
            p_val = pure["image_level_sign_p"]
            sigs.append("***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns")))

        x = np.arange(len(names)) * 1.12
        w = 0.21
        offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
        for key, off, col in zip(arm_labels, offsets, arm_colors):
            bars = ax.bar(x + off, vals[key], width=w, label=key, color=col, edgecolor="white", linewidth=0.6)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.55, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, color="#334155")

        for idx, (dl, sg) in enumerate(zip(deltas, sigs)):
            top_h = max(vals[k][idx] for k in arm_labels)
            badge_col = "#B91C1C" if sg != "ns" else "#64748B"
            ax.text(
                x[idx], top_h + 4.0,
                f"+{dl:.1f}pp ({sg})",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=badge_col,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEF2F2" if sg != "ns" else "#F1F5F9", edgecolor=badge_col, lw=0.7),
            )

        ax.set_title(title, pad=8, color=NAVY)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8.4)
        ax.set_ylim(0, 46.0)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("FPR trên box sai IoU = 0 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=False, fontsize=8.8)
    save_fig(fig, "fig2_cross_family_fpr")


def make_fig3_vstar_dev() -> None:
    s3_2 = json.loads((RES / "session3_qwen3_2b_vstar_summary.json").read_text(encoding="utf-8"))
    s3_4 = json.loads((RES / "session3_qwen3_4b_vstar_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.35), gridspec_kw={"wspace": 0.24})

    # Left: Fallback Oracle by category
    ax = axes[0]
    cats = ["2B Direct\nAttr (n=29)", "4B Direct\nAttr (n=26)", "2B Relative\nPos (n=21)", "4B Relative\nPos (n=26)"]
    nat_fb = [
        s3_2["fallback_oracle"]["by_category"]["direct_attributes"]["acc_before"] * 100,
        s3_4["fallback_oracle"]["by_category"]["direct_attributes"]["acc_before"] * 100,
        s3_2["fallback_oracle"]["by_category"]["relative_position"]["acc_before"] * 100,
        s3_4["fallback_oracle"]["by_category"]["relative_position"]["acc_before"] * 100,
    ]
    ora_fb = [
        s3_2["fallback_oracle"]["by_category"]["direct_attributes"]["acc_after"] * 100,
        s3_4["fallback_oracle"]["by_category"]["direct_attributes"]["acc_after"] * 100,
        s3_2["fallback_oracle"]["by_category"]["relative_position"]["acc_after"] * 100,
        s3_4["fallback_oracle"]["by_category"]["relative_position"]["acc_after"] * 100,
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, nat_fb, width=w, label="Native fallback (3.4MP)", color=SLATE)
    b2 = ax.bar(x + w / 2, ora_fb, width=w, label="GT-box Oracle crop", color=TEAL)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_title("A. Fallback Oracle trên V*Bench (Tập Dev)", color=NAVY)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 123)
    ax.legend(frameon=False, fontsize=8.0, loc="upper right", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Full V*Bench progression
    ax = axes[1]
    methods = ["Native\n(3.4MP)", "HARI v2\n(2×2)", "HARI v3\n(+3×3 fb)", "Oracle\n(GT fb)"]
    v2b = [
        s3_2["overview"]["acc_native"] * 100,
        s3_2["overview"]["acc_v2"] * 100,
        s3_2["overview"]["acc_v3_3x3_fallback"] * 100,
        s3_2["overview"]["acc_oracle_on_fallback"] * 100,
    ]
    v4b = [
        s3_4["overview"]["acc_native"] * 100,
        s3_4["overview"]["acc_v2"] * 100,
        s3_4["overview"]["acc_v3_3x3_fallback"] * 100,
        s3_4["overview"]["acc_oracle_on_fallback"] * 100,
    ]
    x2 = np.arange(len(methods))
    b3 = ax.bar(x2 - w / 2, v2b, width=w, label="Qwen3-VL-2B", color=LIGHT_TEAL)
    b4 = ax.bar(x2 + w / 2, v4b, width=w, label="Qwen3-VL-4B", color=NAVY)
    for b in list(b3) + list(b4):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_title("B. Toàn tập V*Bench (n=191, Tập Dev)", color=NAVY)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x2)
    ax.set_xticklabels(methods, fontsize=8.2)
    ax.set_ylim(60, 102)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "fig3_vstar_dev")


def make_fig4_mme500() -> None:
    m2 = json.loads((RES / "session5_qwen3_2b_mme500_summary.json").read_text(encoding="utf-8"))
    m4 = json.loads((RES / "session5_qwen3_4b_mme500_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.4), gridspec_kw={"width_ratios": [1.0, 1.55], "wspace": 0.22})

    # Left: Overall 2B & 4B
    ax = axes[0]
    groups = ["Qwen3-VL-2B\n(P1 PASS*)", "Qwen3-VL-4B\n(S1 acc OK / tok fail)"]
    nat = [m2["acc_native"] * 100, m4["acc_native"] * 100]
    v2 = [m2["acc_v2_union"] * 100, m4["acc_v2_union"] * 100]
    v3 = [m2["acc_v3_union"] * 100, m4["acc_v3_union"] * 100]
    x = np.arange(2)
    w = 0.24
    for off, vals, lab, col in [
        (-w, nat, "Native (2577 ans-tok)", SLATE),
        (0, v2, "HARI v2", AMBER),
        (w, v3, "HARI v3 (1438/1398)", TEAL),
    ]:
        bs = ax.bar(x + off, vals, width=w, label=lab, color=col)
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_title("A. Tổng thể MME-RealWorld-Lite (n=500)", color=NAVY)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.2)
    ax.set_ylim(38, 60)
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Domain delta (exploratory)
    ax = axes[1]
    doms = ["Monitoring", "Autonomous_Driving", "Diagram and Table", "Remote Sensing", "OCR with Complex Context"]
    short = ["Monitoring\n(n=135)", "Auto. Driving\n(n=154)", "Diagram/Tab\n(n=42)", "Remote Sens.\n(n=64)", "OCR Complex\n(n=105)"]
    d2 = [m2["by_subtask"][k]["v3_vs_native"]["cluster_mean_diff"] * 100 for k in doms]
    d4 = [m4["by_subtask"][k]["v3_vs_native"]["cluster_mean_diff"] * 100 for k in doms]
    x2 = np.arange(len(doms))
    w2 = 0.34
    b2 = ax.bar(x2 - w2 / 2, d2, width=w2, label="2B (v3 − native)", color=LIGHT_TEAL)
    b4 = ax.bar(x2 + w2 / 2, d4, width=w2, label="4B (v3 − native)", color=NAVY)
    ax.axhline(0, color="#334155", linewidth=0.9)
    for b in list(b2) + list(b4):
        h = b.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.35 if h >= 0 else -0.45
        ax.text(b.get_x() + b.get_width() / 2, h + dy, f"{h:+.1f}", ha="center", va=va, fontsize=7.4, fontweight="bold")
    ax.set_title("B. Phân tách 5 Domain — Thăm dò (Image-Clustered Δ, pp)", color=NAVY)
    ax.set_ylabel("Δ Accuracy (v3 − native, pp)")
    ax.set_xticks(x2)
    ax.set_xticklabels(short, fontsize=7.8)
    ax.set_ylim(-6.5, 15.0)
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "fig4_mme500")


def make_fig5_hr4k_8k() -> None:
    h4_2 = json.loads((RES / "session4_qwen3_2b_hr4k_summary.json").read_text(encoding="utf-8"))
    h4_4 = json.loads((RES / "session4_qwen3_4b_hr4k_summary.json").read_text(encoding="utf-8"))
    h8_2 = json.loads((RES / "session5_qwen3_2b_hr8k_summary.json").read_text(encoding="utf-8"))
    h8_4 = json.loads((RES / "session5_qwen3_4b_hr8k_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.45), sharey=True, gridspec_kw={"wspace": 0.10})
    panels = [
        ("Qwen3-VL-2B: HR-4K vs. HR-8K", h4_2, h8_2),
        ("Qwen3-VL-4B: HR-4K vs. HR-8K", h4_4, h8_4),
    ]
    cats = ["Overall\n4K", "Overall\n8K", "Single\n4K", "Single\n8K", "Cross\n4K", "Cross\n8K"]

    for ax, (title, d4, d8) in zip(axes, panels):
        nat = [
            d4["splits"]["overall"]["acc_native"] * 100,
            d8["splits"]["overall"]["acc_native"] * 100,
            d4["splits"]["single"]["acc_native"] * 100,
            d8["splits"]["single"]["acc_native"] * 100,
            d4["splits"]["cross"]["acc_native"] * 100,
            d8["splits"]["cross"]["acc_native"] * 100,
        ]
        v2 = [
            d4["splits"]["overall"]["acc_v2_union"] * 100,
            d8["splits"]["overall"]["acc_v2_union"] * 100,
            d4["splits"]["single"]["acc_v2_union"] * 100,
            d8["splits"]["single"]["acc_v2_union"] * 100,
            d4["splits"]["cross"]["acc_v2_union"] * 100,
            d8["splits"]["cross"]["acc_v2_union"] * 100,
        ]
        v3 = [
            d4["splits"]["overall"]["acc_v3_union"] * 100,
            d8["splits"]["overall"]["acc_v3_union"] * 100,
            d4["splits"]["single"]["acc_v3_union"] * 100,
            d8["splits"]["single"]["acc_v3_union"] * 100,
            d4["splits"]["cross"]["acc_v3_union"] * 100,
            d8["splits"]["cross"]["acc_v3_union"] * 100,
        ]
        x = np.arange(len(cats)) * 1.15
        w = 0.28
        for off, vals, lab, col in [
            (-w, nat, "Native (~3.3k ans-tok)", SLATE),
            (0, v2, "HARI v2_union", AMBER),
            (w, v3, "HARI v3_union (~1.4k ans-tok)", TEAL),
        ]:
            bs = ax.bar(x + off, vals, width=w, label=lab, color=col, edgecolor="white", linewidth=0.5)
            for b in bs:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
        ax.axvline(1.5 * 1.15, color="#CBD5E1", linestyle=":", linewidth=1.1)
        ax.axvline(3.5 * 1.15, color="#CBD5E1", linestyle=":", linewidth=1.1)
        ax.set_title(title, color=NAVY)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=8.0)
        ax.set_ylim(45, 96)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Accuracy (4-cycle, 800 rows, %)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False, fontsize=8.6)
    save_fig(fig, "fig5_hr4k_8k")


if __name__ == "__main__":
    make_fig1_causal_4arm()
    make_fig2_cross_family_fpr()
    make_fig3_vstar_dev()
    make_fig4_mme500()
    make_fig5_hr4k_8k()
    print("ALL 5 FIGURES GENERATED CLEANLY!")
