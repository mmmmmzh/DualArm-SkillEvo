#!/usr/bin/env python3
"""Render publication-grade figures for DualArm-SkillEvo from verified CSV data."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

# Typography & clean visual theme
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FAFBF9"
plt.rcParams["axes.facecolor"] = "#FFFFFF"

BG = "#FAFBF9"
INK = "#162A2C"
MUTED = "#55686A"
GRID = "#E3E8E6"
TEAL = "#0F766E"
TEAL_LIGHT = "#E6F4F1"
TEAL_MID = "#2A9D8F"
SLATE = "#334E68"
SLATE_LIGHT = "#EAF0F6"
AMBER = "#D97706"
AMBER_LIGHT = "#FEF3C7"
CORAL = "#C84B31"
CORAL_LIGHT = "#FDECEC"
GREEN = "#15803D"
GREEN_LIGHT = "#DCFCE7"


def resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    if (here.parent.parent / "data").is_dir():
        return here.parent.parent
    return Path(r"C:\Users\梅哲豪\.gemini\antigravity\brain\8cb04fcb-f379-4d28-bb16-d29354ca3521\scratch\repos\DualArm-SkillEvo")


def draw_fig1_framework(root: Path) -> Path:
    fig = plt.figure(figsize=(14.0, 7.6), dpi=220, facecolor=BG)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Header
    ax.text(2.0, 58.6, "DualArm-SkillEvo: Cross-Episode Skill Self-Evolution & Hierarchical Failure Attribution",
            fontsize=17.5, fontweight="bold", color=INK)
    ax.text(2.0, 55.6, "RoboTwin Bimanual Manipulation (put_bottles_dustbin)  ·  Branch-Trace Feedback + Regression-Guarded Selection",
            fontsize=10.5, color=MUTED)
    ax.plot([2.0, 98.0], [54.0, 54.0], color="#D2DCD8", lw=1.2)

    # 4 Architecture cards
    cards = [
        (
            2.2, 31.0, 21.5, 20.5, SLATE_LIGHT, SLATE,
            "01  Bimanual Execution",
            "RoboTwin Paired Rollout",
            [
                "• Locked 3-bottle + bin initial poses",
                "• Dual-arm grasp, stage & handoff",
                "• Logs: action calls, bottle poses,",
                "  code branch trigger events",
                "• Official 3D bin-bounds check",
            ],
        ),
        (
            26.6, 31.0, 22.0, 20.5, AMBER_LIGHT, AMBER,
            "02  Hierarchical Attribution",
            "3-Stage Fault Localization",
            [
                "• Stage 1: Pre-close pose shift",
                "  & staging upright verification",
                "• Stage 2: Handoff lift height",
                "  (40 mm threshold check)",
                "• Stage 3: Post-release bin check",
                "• Separates active vs. unhit code",
            ],
        ),
        (
            51.5, 31.0, 21.5, 20.5, TEAL_LIGHT, TEAL,
            "03  LLM Skill Revision",
            "Constrained Candidate Patch",
            [
                "• Input: skill source + failure trace",
                "  + verified branch trigger logs",
                "• Generates explicit repair hypothesis",
                "• Static safety & scope checks",
                "• Compiles runnable Python skill",
            ],
        ),
        (
            75.8, 31.0, 22.0, 20.5, GREEN_LIGHT, GREEN,
            "04  Cross-Round Selection",
            "Regression-Guarded Ranking",
            [
                "• Guard-scene regression check",
                "  (must retain prior successes)",
                "• Rank 1: Full-task success count",
                "• Rank 2: Binned bottle count",
                "• Rank 3: Min motion commands",
            ],
        ),
    ]

    for x, y, w, h, fc, ec, title, sub, bullets in cards:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.1",
                             facecolor="white", edgecolor=ec, linewidth=1.8)
        ax.add_patch(box)
        header_band = FancyBboxPatch((x, y + h - 4.7), w, 4.7, boxstyle="round,pad=0.3,rounding_size=1.1",
                                     facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(header_band)
        ax.text(x + 1.0, y + h - 2.0, title, fontsize=11.0, fontweight="bold", color=INK, va="center")
        ax.text(x + 1.0, y + h - 3.9, sub, fontsize=8.8, color=ec, fontweight="bold", va="center")
        by = y + h - 6.7
        for b in bullets:
            ax.text(x + 1.0, by, b, fontsize=8.6, color=INK, va="top")
            by -= 2.35

    # Forward arrows between cards
    for x1, x2 in [(24.0, 26.3), (48.9, 51.2), (73.3, 75.5)]:
        arr = FancyArrowPatch((x1, 41.2), (x2, 41.2), arrowstyle="-|>,head_length=7,head_width=4.5",
                              color=TEAL, linewidth=2.2)
        ax.add_patch(arr)

    # Cross-episode feedback loop arrow under cards
    loop_y = 26.6
    ax.plot([86.8, 86.8], [30.7, loop_y], color=CORAL, lw=2.0, ls="--", zorder=2)
    ax.plot([86.8, 37.6], [loop_y, loop_y], color=CORAL, lw=2.0, ls="--", zorder=2)
    arr_back = FancyArrowPatch((37.6, loop_y), (37.6, 30.7), arrowstyle="-|>,head_length=7,head_width=4.5",
                               color=CORAL, linewidth=2.0, linestyle="--", zorder=3)
    ax.add_patch(arr_back)
    pill = FancyBboxPatch((42.0, loop_y - 1.55), 41.5, 3.1, boxstyle="round,pad=0.2,rounding_size=1.3",
                          facecolor="#FFF5F3", edgecolor=CORAL, linewidth=1.4, zorder=5)
    ax.add_patch(pill)
    ax.text(62.75, loop_y, "Cross-Episode Feedback: Verified Branch Triggers + Per-Bottle Outcomes",
            fontsize=8.8, fontweight="bold", color=CORAL, ha="center", va="center", zorder=6)

    # Bottom section: Real Blind Attribution Breakdown (Batch 1: 72 bottle-trials, 15 failures)
    sec = FancyBboxPatch((2.2, 2.8), 95.6, 20.5, boxstyle="round,pad=0.3,rounding_size=1.1",
                         facecolor="white", edgecolor="#CBD7D3", linewidth=1.4)
    ax.add_patch(sec)
    ax.text(4.0, 20.8, "Empirical Hierarchical Failure Attribution  (Batch 1 Blind Set: 12 Unseen Layouts × 2 Runs = 72 Bottle-Trials)",
            fontsize=11.5, fontweight="bold", color=INK)
    ax.text(4.0, 18.4, "All 34 direct-grasp bottles succeeded (100%). All 15 unbinned failures occurred in the 38 bimanual-handoff bottle-trials:",
            fontsize=9.3, color=MUTED)

    # Stacked horizontal bar for 15 failures (2, 7, 6)
    bar_x0, bar_y, bar_w, bar_h = 4.0, 11.4, 92.0, 5.0
    segs = [
        (2, "#64748B", "2  (13.3%)", "Stage 1: Post-Staging Instability\n(Right-arm staging failed upright check)"),
        (7, TEAL,      "7  (46.7%)", "Stage 2: Handoff Lift < 40 mm\n(Left-arm grasp/lift failed threshold)"),
        (6, SLATE,     "6  (40.0%)", "Stage 3: Post-Lift Placement Miss\n(Passed lift check yet missed bin bounds)"),
    ]
    cur = bar_x0
    for idx_seg, (count, color, label, desc) in enumerate(segs):
        sw = bar_w * (count / 15.0)
        rect = FancyBboxPatch((cur + 0.2, bar_y), sw - 0.4, bar_h,
                              boxstyle="round,pad=0.05,rounding_size=0.6",
                              facecolor=color, edgecolor="white", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(cur + sw / 2, bar_y + bar_h / 2, label, color="white",
                fontsize=11.5, fontweight="bold", ha="center", va="center")
        if idx_seg == 0:
            ax.text(cur + 0.3, bar_y - 1.3, desc, color=INK,
                    fontsize=8.5, ha="left", va="top", linespacing=1.35)
        else:
            ax.text(cur + sw / 2, bar_y - 1.3, desc, color=INK,
                    fontsize=8.6, ha="center", va="top", linespacing=1.35)
        cur += sw

    # Key insight pill
    note_box = FancyBboxPatch((4.0, 3.8), 92.0, 2.7, boxstyle="round,pad=0.15,rounding_size=0.6",
                              facecolor=TEAL_LIGHT, edgecolor=TEAL_MID, linewidth=1.0)
    ax.add_patch(note_box)
    ax.text(50.0, 5.15,
            "Key Diagnostic Finding: 6 of 15 failures (40%) already passed the 40 mm lift check — attributing failure requires separating execution checks from final 3D object placement.",
            fontsize=8.9, fontweight="bold", color=TEAL, ha="center", va="center")

    out = root / "docs/figures/fig1_framework_attribution.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def draw_fig2_heldout12(root: Path) -> Path:
    csv_path = root / "data/heldout_12_layouts.csv"
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8-sig")))

    fig = plt.figure(figsize=(14.2, 7.6), dpi=220, facecolor=BG)
    fig.suptitle("Held-Out 12-Layout Paired Evaluation: Best Candidate Raises Success from 33.3% to 58.3%",
                 x=0.03, y=0.965, ha="left", fontsize=16.5, fontweight="bold", color=INK)
    fig.text(0.03, 0.922,
             "36 paired rollouts on 12 unseen RoboTwin layouts (identical initial poses)  ·  Best candidate B preserves 4/4 baseline successes with 0 regression",
             fontsize=10.2, color=MUTED)

    # Left panel: 12x3 paired layout matrix
    ax_mat = fig.add_axes([0.03, 0.09, 0.54, 0.78])
    ax_mat.set_xlim(-0.2, 10.6)
    ax_mat.set_ylim(-0.6, 13.0)
    ax_mat.axis("off")

    ax_mat.text(0.0, 12.5, "A. Per-Layout & Per-Bottle Outcomes (L01–L12)", fontsize=12.0, fontweight="bold", color=INK)
    headers = [(0.1, "Layout"), (1.45, "Seed"), (3.1, "A · Baseline"), (5.35, "B · Best Cand."), (7.6, "C · Re-align"), (9.45, "B vs. A")]
    for hx, htxt in headers:
        ha = "left" if hx < 2.0 else "center"
        ax_mat.text(hx, 11.75, htxt, fontsize=9.5, fontweight="bold", color=MUTED, ha=ha, va="center")
    ax_mat.plot([0.0, 10.4], [11.35, 11.35], color="#C8D3CF", lw=1.2)

    for idx, r in enumerate(rows):
        y = 10.75 - idx * 0.92
        lid = r["layout_id"]
        seed = r["requested_seed"]
        a_ok = int(r["A_official"])
        b_ok = int(r["B_official"])
        c_ok = int(r["C_official"])

        if idx % 2 == 1:
            ax_mat.add_patch(FancyBboxPatch((0.0, y - 0.39), 10.4, 0.78,
                                            boxstyle="round,pad=0.02,rounding_size=0.12",
                                            facecolor="#F3F6F5", edgecolor="none"))
        ax_mat.text(0.1, y, lid, fontsize=9.6, fontweight="bold", color=INK, va="center")
        ax_mat.text(1.45, y, seed, fontsize=9.0, color=MUTED, va="center")

        for col_x, prefix, ok in [(3.1, "A", a_ok), (5.35, "B", b_ok), (7.6, "C", c_ok)]:
            b_vals = [int(r[f"{prefix}_bottles1"]), int(r[f"{prefix}_bottles2"]), int(r[f"{prefix}_bottles3"])]
            fc = GREEN_LIGHT if ok else "#F8EDEC"
            ec = "#38A169" if ok else "#D99B95"
            ax_mat.add_patch(FancyBboxPatch((col_x - 0.92, y - 0.32), 1.84, 0.64,
                                            boxstyle="round,pad=0.02,rounding_size=0.16",
                                            facecolor=fc, edgecolor=ec, lw=1.0))
            for bi, bv in enumerate(b_vals):
                cx = col_x - 0.58 + bi * 0.30
                dot_fc = TEAL if bv else "white"
                dot_ec = TEAL if bv else CORAL
                ax_mat.scatter([cx], [y], s=78, facecolor=dot_fc, edgecolor=dot_ec, linewidths=1.3, zorder=5)
            tag = "PASS" if ok else "FAIL"
            tag_c = GREEN if ok else CORAL
            ax_mat.text(col_x + 0.50, y, tag, fontsize=8.0, fontweight="bold", color=tag_c, ha="center", va="center")

        # B vs A delta badge
        if b_ok == 1 and a_ok == 0:
            ax_mat.add_patch(FancyBboxPatch((8.72, y - 0.28), 1.48, 0.56,
                                            boxstyle="round,pad=0.02,rounding_size=0.18",
                                            facecolor=TEAL, edgecolor="none"))
            ax_mat.text(9.46, y, "+Rescued", fontsize=8.0, fontweight="bold", color="white", ha="center", va="center")
        elif b_ok == 1 and a_ok == 1:
            ax_mat.text(9.46, y, "Retained", fontsize=8.2, fontweight="bold", color=GREEN, ha="center", va="center")
        else:
            ax_mat.text(9.46, y, "Both Fail", fontsize=8.0, color="#8A999B", ha="center", va="center")

    # Legend at bottom of matrix
    ax_mat.scatter([0.25], [-0.25], s=78, facecolor=TEAL, edgecolor=TEAL, linewidths=1.3, zorder=5)
    ax_mat.text(0.5, -0.25, "Bottle binned (1, 2, 3 left to right)", fontsize=8.5, color=MUTED, va="center")
    ax_mat.scatter([4.6], [-0.25], s=78, facecolor="white", edgecolor=CORAL, linewidths=1.3, zorder=5)
    ax_mat.text(4.85, -0.25, "Bottle unbinned", fontsize=8.5, color=MUTED, va="center")

    # Top-right panel: Full-task success rate
    ax_top = fig.add_axes([0.62, 0.53, 0.35, 0.33])
    names = ["A · Baseline\n(6 cm offset)", "B · Best Cand.\n(2 cm offset)", "C · Re-align\n(Handoff check)"]
    counts = [sum(int(r["A_official"]) for r in rows),
              sum(int(r["B_official"]) for r in rows),
              sum(int(r["C_official"]) for r in rows)]
    rates = [c / 12.0 * 100.0 for c in counts]
    colors = ["#8DA2B5", TEAL, "#4A7C9B"]

    bars = ax_top.bar(names, rates, width=0.52, color=colors, edgecolor="none", zorder=3)
    ax_top.set_ylim(0, 88)
    ax_top.set_ylabel("Full-Task Success (%)", fontsize=9.5, color=INK, fontweight="bold")
    ax_top.set_title("B. Full-Task Success Rate (3/3 Bottles Binned)", loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=10)
    ax_top.grid(axis="y", color=GRID, linestyle="--", linewidth=0.9, zorder=0)
    ax_top.spines[["top", "right"]].set_visible(False)
    ax_top.spines[["left", "bottom"]].set_color("#B8C4C0")
    ax_top.tick_params(axis="x", labelsize=8.8, colors=INK)
    ax_top.tick_params(axis="y", labelsize=8.8, colors=MUTED)

    for bar, rate, cnt in zip(bars, rates, counts):
        ax_top.text(bar.get_x() + bar.get_width() / 2, rate + 2.2,
                    f"{rate:.1f}%\n({cnt}/12)", ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold", color=INK)

    # Gain annotation arrow A -> B
    ax_top.annotate("+25.0 pp · 0 regression",
                    xy=(0.73, 58.5), xytext=(-0.22, 76.5),
                    fontsize=9.0, fontweight="bold", color=TEAL,
                    bbox=dict(boxstyle="round,pad=0.32", fc=TEAL_LIGHT, ec=TEAL, lw=1.1),
                    arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.6, connectionstyle="arc3,rad=-0.16"))

    # Bottom-right panel: Per-bottle completion count
    ax_bot = fig.add_axes([0.62, 0.11, 0.35, 0.31])
    bottles = ["Bottle 1", "Bottle 2", "Bottle 3"]
    a_b = [sum(int(r[f"A_bottles{i}"]) for r in rows) for i in (1, 2, 3)]
    b_b = [sum(int(r[f"B_bottles{i}"]) for r in rows) for i in (1, 2, 3)]
    c_b = [sum(int(r[f"C_bottles{i}"]) for r in rows) for i in (1, 2, 3)]

    x = np.arange(3)
    w = 0.25
    b1 = ax_bot.bar(x - w, a_b, width=w, color="#8DA2B5", label="A · Baseline", zorder=3)
    b2 = ax_bot.bar(x,     b_b, width=w, color=TEAL,      label="B · Best Cand.", zorder=3)
    b3 = ax_bot.bar(x + w, c_b, width=w, color="#4A7C9B", label="C · Re-align", zorder=3)

    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax_bot.text(bar.get_x() + bar.get_width() / 2, h + 0.28, f"{int(h)}",
                        ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)

    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(bottles, fontsize=9.5, color=INK)
    ax_bot.set_ylim(0, 14.5)
    ax_bot.set_yticks([0, 3, 6, 9, 12])
    ax_bot.set_ylabel("Binned Count (out of 12)", fontsize=9.5, color=INK, fontweight="bold")
    ax_bot.set_title("C. Per-Bottle Success Breakdown (Gain Concentrated on Bottle 3)", loc="left", fontsize=11.0, fontweight="bold", color=INK, pad=8)
    ax_bot.grid(axis="y", color=GRID, linestyle="--", linewidth=0.9, zorder=0)
    ax_bot.spines[["top", "right"]].set_visible(False)
    ax_bot.spines[["left", "bottom"]].set_color("#B8C4C0")
    ax_bot.legend(frameon=False, fontsize=8.3, ncol=3, loc="upper right")

    out = root / "docs/figures/fig2_heldout12_heatmap.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def draw_fig3_84sims(root: Path) -> Path:
    # Read verified CSVs
    b1_rows = list(csv.DictReader((root / "data/batch1_dev_25.csv").open("r", encoding="utf-8-sig")))
    b2_rows = list(csv.DictReader((root / "data/batch2_dev_35.csv").open("r", encoding="utf-8-sig")))

    def agg_b1(role: str):
        sub = [r for r in b1_rows if r["role"] == role]
        return sum(int(r["official"]) for r in sub), sum(int(r["motions"]) for r in sub)

    def agg_b2(arm: str, role: str):
        sub = [r for r in b2_rows if r["arm"] == arm and r["role"] == role]
        tasks = sum(1 for r in sub if r["current"] == "111")
        motions = sum(int(r["motions"]) for r in sub)
        return tasks, motions

    k_t, k_m = agg_b1("K")
    s2_t, s2_m = agg_b1("S2")
    s3_t, s3_m = agg_b1("S3")
    r2_t, r2_m = agg_b1("R2")
    r3_t, r3_m = agg_b1("R3")

    n1_t, n1_m = agg_b2("S", "N1")
    n2_t, n2_m = agg_b2("S", "N2")
    n3_t, n3_m = agg_b2("S", "N3")
    f1_t, f1_m = agg_b2("R", "F1")
    f2_t, f2_m = agg_b2("R", "F2")
    f3_t, f3_m = agg_b2("R", "F3")

    fig = plt.figure(figsize=(14.2, 7.2), dpi=220, facecolor=BG)
    fig.suptitle("Matched-Budget Comparison: Feedback Iteration vs. Independent Search (84 Total Simulations)",
                 x=0.03, y=0.962, ha="left", fontsize=16.2, fontweight="bold", color=INK)
    fig.text(0.03, 0.916,
             "Two 3-round batches (49 + 35 = 84 simulations)  ·  Identical starting skill, proposal count, and 5-layout validation budget",
             fontsize=10.2, color=MUTED)

    # Left subplot: Batch 1 (49 sims)
    ax1 = fig.add_axes([0.06, 0.23, 0.41, 0.61])
    rounds = np.arange(3)
    w = 0.34
    fb1 = [k_t, r2_t, r3_t]
    in1 = [k_t, s2_t, s3_t]
    fb1_m = [k_m, r2_m, r3_m]
    in1_m = [k_m, s2_m, s3_m]

    bars_fb1 = ax1.bar(rounds - w / 2, fb1, width=w, color=TEAL, label="Feedback Iteration (R)", zorder=3)
    bars_in1 = ax1.bar(rounds + w / 2, in1, width=w, color="#6E8CA0", label="Independent Search (S)", zorder=3)

    for b, m in zip(bars_fb1, fb1_m):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.14, f"{h}/5\n({m} cmds)",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEAL)
    for b, m in zip(bars_in1, in1_m):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.14, f"{h}/5\n({m} cmds)",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=SLATE)

    ax1.set_xticks(rounds)
    ax1.set_xticklabels(["Round 1\n(Shared K)", "Round 2\n(R2 vs S2)", "Round 3\n(R3 vs S3)"], fontsize=9.5, color=INK)
    ax1.set_ylim(0, 6.7)
    ax1.set_yticks([0, 1, 2, 3, 4, 5])
    ax1.set_ylabel("Dev Tasks Solved (out of 5)", fontsize=10.0, fontweight="bold", color=INK)
    ax1.set_title("Batch 1 · 49 Sims (25 Dev + 24 Blind)", loc="left", fontsize=11.8, fontweight="bold", color=INK, pad=10)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.9, zorder=0)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.spines[["left", "bottom"]].set_color("#B8C4C0")
    ax1.legend(frameon=False, fontsize=8.8, loc="upper right")

    ax1.text(1.50, 5.15, "Both select K (5/5, 357 cmds)\n12-Layout Blind: S 6/12 vs R 5/12 (1 flip on T09)",
             ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK, linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.38", fc=TEAL_LIGHT, ec=TEAL_MID, lw=1.0))

    # Right subplot: Batch 2 (35 sims)
    ax2 = fig.add_axes([0.55, 0.23, 0.42, 0.61])
    fb2 = [f1_t, f2_t, f3_t]
    in2 = [n1_t, n2_t, n3_t]
    fb2_m = [f1_m, f2_m, f3_m]
    in2_m = [n1_m, n2_m, n3_m]

    ax2.axhline(3, color=AMBER, linestyle=":", linewidth=1.6, zorder=2, label="Baseline H (3/5)")
    bars_fb2 = ax2.bar(rounds - w / 2, fb2, width=w, color=TEAL, label="Feedback Iteration (F1–F3)", zorder=3)
    bars_in2 = ax2.bar(rounds + w / 2, in2, width=w, color="#6E8CA0", label="Independent Search (N1–N3)", zorder=3)

    for b, m in zip(bars_fb2, fb2_m):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.14, f"{h}/5\n({m} cmds)",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEAL)
    for b, m in zip(bars_in2, in2_m):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.14, f"{h}/5\n({m} cmds)",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=SLATE)

    ax2.set_xticks(rounds)
    ax2.set_xticklabels(["Round 1\n(F1 vs N1)", "Round 2\n(F2 vs N2)", "Round 3\n(F3 vs N3)"], fontsize=9.5, color=INK)
    ax2.set_ylim(0, 6.4)
    ax2.set_yticks([0, 1, 2, 3, 4, 5])
    ax2.set_ylabel("Dev Tasks Solved (out of 5)", fontsize=10.0, fontweight="bold", color=INK)
    ax2.set_title("Batch 2 · 35 Sims (5 Baseline H + 30 Candidates)", loc="left", fontsize=11.8, fontweight="bold", color=INK, pad=10)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.9, zorder=0)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.spines[["left", "bottom"]].set_color("#B8C4C0")
    ax2.legend(frameon=False, fontsize=8.6, loc="upper right")

    ax2.annotate(f"Motion-cost tie-break:\nF1 ({f1_m} cmds) beats F2 ({f2_m} cmds)\nat equal 3/5 (13/15 bottles)",
                 xy=(0 - w / 2, 3.65), xytext=(0.15, 5.15),
                 fontsize=8.3, fontweight="bold", color=AMBER,
                 bbox=dict(boxstyle="round,pad=0.35", fc=AMBER_LIGHT, ec=AMBER, lw=1.0),
                 arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.5))

    # Bottom summary banner
    ax_note = fig.add_axes([0.03, 0.03, 0.94, 0.11])
    ax_note.set_xlim(0, 100)
    ax_note.set_ylim(0, 10)
    ax_note.axis("off")
    ax_note.add_patch(FancyBboxPatch((0.2, 0.8), 99.6, 8.2, boxstyle="round,pad=0.2,rounding_size=0.8",
                                     facecolor="white", edgecolor="#CBD7D3", lw=1.3))
    ax_note.text(2.0, 6.6, "Key Empirical Takeaway Across 84 Matched Simulations:",
                 fontsize=9.8, fontweight="bold", color=INK, va="center")
    ax_note.text(2.0, 3.0,
                 "1) Regression protection + motion-cost ranking prevents mid-search degradation (e.g. rejecting R3/F3 regressions and breaking F1 vs F2 ties by motion count).\n"
                 "2) Branch-trigger tracing caught an unexecuted branch in Batch 1 (seed 1620), showing why raw LLM feedback needs verified execution traces to outperform independent search.",
                 fontsize=8.8, color=MUTED, va="center", linespacing=1.4)

    out = root / "docs/figures/fig3_84sim_comparison.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def main() -> None:
    root = resolve_repo_root()
    (root / "docs/figures").mkdir(parents=True, exist_ok=True)
    for fn in (draw_fig1_framework, draw_fig2_heldout12, draw_fig3_84sims):
        p = fn(root)
        print("Rendered:", p)


if __name__ == "__main__":
    main()
