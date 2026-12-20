<div align="center">

# DualArm-SkillEvo

**Cross-Episode Skill Self-Evolution & Hierarchical Failure Attribution for Bimanual Robotic Manipulation**

*面向机器人操作智能体的双臂协作与技能自进化（RoboTwin）*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Benchmark: RoboTwin](https://img.shields.io/badge/Benchmark-RoboTwin-0F766E)](https://github.com/TianxingChen/RoboTwin)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Project Page](https://img.shields.io/badge/Project%20Page-Interactive%20Demos-1D5B8C)](https://mmmmmzh.github.io/DualArm-SkillEvo/)

</div>

---

## Overview

**DualArm-SkillEvo** is an evidence-bound, cross-episode skill self-evolution framework built for dual-arm robotic grasping, handoff, and multi-object placement in **RoboTwin** (`put_bottles_dustbin`).

Instead of treating LLM code generation as blind black-box trial-and-error, the framework couples **hierarchical failure attribution**, **branch-execution trace feedback**, and **regression-guarded cross-round selection**:

- **Hierarchical Failure Attribution:** Localizes failures across three physical stages — *pre-close object pose shift & staging uprightness*, *handoff lift height (`40 mm` threshold)*, and *post-release 3D object placement* — while separating active executed branches from unexecuted code.
- **Branch-Trace Feedback Loop:** Feeds verified code-branch trigger records and per-object execution outcomes back to the LLM to propose constrained, statically checked skill revisions.
- **Regression-Guarded Cross-Round Selection:** Filters candidates on guard regression scenes first, then ranks surviving skills hierarchically by **full-task success**, **binned object count**, and **minimum motion command overhead**.

### Key Verified Results

| Experiment | Evaluation Protocol | Headline Result |
| :--- | :--- | :--- |
| **Held-Out 12-Layout Evaluation** | 12 unseen RoboTwin layouts × 3 frozen skills (36 paired rollouts, identical initial poses) | **33.3% → 58.3%** (`4/12 → 7/12`), **100% retention** of all 4 baseline successes (**0 regression**) |
| **Feedback vs. Independent Search** | 2 matched-budget 3-round batches (**49 + 35 = 84 simulations**, 252 bottle-trials) | Regression guard + motion-cost ranking prevents degradation; reveals branch-trace verification as critical bottleneck |
| **Blind Handoff Attribution** | 12 unseen layouts × 2 runs (24 rollouts, 72 bottle-trials, 15 failures) | **100% (34/34)** direct grasps succeed; all **15** failures occur in handoff (**2** staging · **7** lift <40 mm · **6** post-lift placement) |

---

## 1. Framework & Hierarchical Failure Attribution

![DualArm-SkillEvo Framework and Hierarchical Failure Attribution](docs/figures/fig1_framework_attribution.png)

In the 12-layout blind evaluation (`72` bottle-trials), every single failure (`15/15`) occurred after a right-to-left bimanual handoff, whereas all `34/34` direct grasps succeeded. Crucially, **6 of 15 failures (40.0%) already cleared the 40 mm handoff lift check** yet still missed the final 3D dustbin bounds — demonstrating why attribution must separate execution-stage signals from final object placement.

---

## 2. Held-Out 12-Layout Paired Evaluation (`33.3% → 58.3%`)

All three frozen skills (**A:** baseline `6 cm` grasp offset, **B:** best candidate `2 cm` grasp offset, **C:** handoff displacement check + re-alignment) were evaluated in rotated execution orders on 12 unseen layouts (`L01–L12`) with verified identical initial bottle and bin poses.

![Held-Out 12-Layout Paired Evaluation](docs/figures/fig2_heldout12_heatmap.png)

| Frozen Skill | Modification | Full-Task Success (3/3) | Bottle 1 | Bottle 2 | Bottle 3 | vs. Baseline A |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A (Baseline)** | Original `6 cm` grasp offset | 4 / 12 (`33.3%`) | 12/12 | 10/12 | 5/12 | — |
| **B (Best Candidate)** | Grasp offset reduced to `2 cm` | **7 / 12 (`58.3%`)** | 12/12 | 10/12 | **8/12** | **+3 rescued (`L01, L04, L08`), 0 regression** |
| **C (Re-alignment)** | Added pre-close shift check on top of B | 6 / 12 (`50.0%`) | 12/12 | **11/12** | 6/12 | +2 rescued (`L01, L12`), 0 regression vs. A |

### Synchronized Side-by-Side Rollout Demos

*Previews loop at 2.8× speed. Click any preview to view the original-speed MP4.*

<table>
  <thead>
    <tr>
      <th width="50%">Layout L04 (seed 8540) — Best Candidate B Rescues Full Task</th>
      <th width="50%">Layout L01 (seed 8120) — B & C Rescue Bottle 2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="docs/demos/heldout_L04_rescue.mp4"><img src="docs/demos/heldout_L04_rescue.gif" width="100%" alt="Held-out L04 side-by-side rollout"></a></td>
      <td><a href="docs/demos/heldout_L01_rescue.mp4"><img src="docs/demos/heldout_L01_rescue.gif" width="100%" alt="Held-out L01 side-by-side rollout"></a></td>
    </tr>
    <tr>
      <td><b>A:</b> 2/3 (fails Bottle 3) · <b>B:</b> <b>3/3 PASS</b> · <b>C:</b> 2/3 (Bottle 3 at 198.0 mm &lt; 200 mm). <a href="docs/demos/heldout_L04_rescue.mp4">Full MP4</a></td>
      <td><b>A:</b> 2/3 (fails Bottle 2) · <b>B:</b> <b>3/3 PASS</b> · <b>C:</b> <b>3/3 PASS</b>. <a href="docs/demos/heldout_L01_rescue.mp4">Full MP4</a></td>
    </tr>
    <tr>
      <th>Layout L08 (seed 1340) — Best Candidate B Rescues Bottle 3</th>
      <th>Layout L12 (seed 4160) — Boundary Margin Case (C Rescues Bottle 2)</th>
    </tr>
    <tr>
      <td><a href="docs/demos/heldout_L08_rescue.mp4"><img src="docs/demos/heldout_L08_rescue.gif" width="100%" alt="Held-out L08 side-by-side rollout"></a></td>
      <td><a href="docs/demos/heldout_L12_comparison.mp4"><img src="docs/demos/heldout_L12_comparison.gif" width="100%" alt="Held-out L12 side-by-side rollout"></a></td>
    </tr>
    <tr>
      <td><b>A:</b> 2/3 (fails Bottle 3) · <b>B:</b> <b>3/3 PASS</b> (253.4 mm) · <b>C:</b> 2/3 (196.7 mm). <a href="docs/demos/heldout_L08_rescue.mp4">Full MP4</a></td>
      <td><b>A:</b> 2/3 · <b>B:</b> 2/3 (Bottle 2 at 199.5 mm) · <b>C:</b> <b>3/3 PASS</b> (203.3 mm). <a href="docs/demos/heldout_L12_comparison.mp4">Full MP4</a></td>
    </tr>
  </tbody>
</table>

---

## 3. Matched-Budget Comparison: Feedback Iteration vs. Independent Search (`84` Simulations)

To rigorously isolate whether cross-round execution feedback outperforms independent search under identical budgets, we ran **two 3-round batches totaling 84 verified simulations** (`Batch 1: 25 dev + 24 blind = 49 sims`; `Batch 2: 5 baseline + 30 candidates = 35 sims`).

![Matched-Budget Comparison Across 84 Simulations](docs/figures/fig3_84sim_comparison.png)

### Diagnostic Case Demos from the 84-Simulation Study

<table>
  <thead>
    <tr>
      <th width="33%">Batch 1 · Seed 1620<br>Why Branch-Trigger Logs Matter</th>
      <th width="33%">Batch 2 · Seed 4160<br>3-Round Pre-Close Shift Attribution</th>
      <th width="34%">Blind · T09 (seed 3380)<br>Same-Code Handoff Lift Divergence</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="docs/demos/batch1_1620_branch_trace.mp4"><img src="docs/demos/batch1_1620_branch_trace.gif" width="100%" alt="Batch 1 seed 1620 K vs R2 vs R3"></a></td>
      <td><a href="docs/demos/batch2_4160_feedback_3r.mp4"><img src="docs/demos/batch2_4160_feedback_3r.gif" width="100%" alt="Batch 2 seed 4160 F1 vs F2 vs F3"></a></td>
      <td><a href="docs/demos/blind_T09_handoff_fork.mp4"><img src="docs/demos/blind_T09_handoff_fork.gif" width="100%" alt="Blind T09 S vs R handoff divergence"></a></td>
    </tr>
    <tr>
      <td>R3 reverted a branch in R2 that <b>never executed</b> in any rollout. Tracking active branch events prevents false fault attribution. <a href="docs/demos/batch1_1620_branch_trace.mp4">MP4</a></td>
      <td>F1/F2/F3 intercepted Bottle 2 pre-close shifts (<code>34.3 / 31.8 / 45.1 mm</code>) and pinpointed withdrawal as the next bottleneck. <a href="docs/demos/batch2_4160_feedback_3r.mp4">MP4</a></td>
      <td>Identical skill K: left-arm lift reaches <code>97.8 mm</code> (S, PASS) vs. <code>27.0 mm</code> (R, FAIL) after a <code>1.94 mm</code> staging offset. <a href="docs/demos/blind_T09_handoff_fork.mp4">MP4</a></td>
    </tr>
  </tbody>
</table>

---

## Repository Structure

```text
DualArm-SkillEvo/
├── rsi_loop/                 # Core self-evolution framework (attribution, candidate review, selection, campaign runner)
│   ├── failure_attribution.py   # Hierarchical pre-close / lift / placement & branch-trigger attribution
│   ├── selection.py             # Regression-guarded task-completion + motion-cost ranking
│   ├── feedback_study.py        # Matched-budget feedback vs. independent search orchestration
│   ├── s2_search.py             # Multi-round search and candidate proposal dispatch
│   ├── validation_audit.py      # Official 3D pose & paired-seed integrity verification
│   └── campaign.py              # Cross-round campaign state machine & rollback protection
├── data/                     # Verified CSV tables behind every figure (12-layout + 84-sim batches)
├── scripts/
│   └── render_figures.py     # Reproduces all publication figures in docs/figures/ directly from data/
├── docs/
│   ├── index.html            # Interactive GitHub Pages project showcase
│   ├── figures/              # High-DPI architecture & quantitative result figures
│   └── demos/                # Synchronized GIF previews & original-speed MP4 rollouts
└── tests/                    # Pure-Python CPU unit tests for attribution, selection, and audit logic
```

## Quickstart (Local Verification)

Only Python 3.10+ standard library is required for the core unit tests; `matplotlib` and `numpy` are required to regenerate figures.

```bash
# 1. Run CPU unit tests for attribution, selection, and audit modules
python -m unittest discover -s tests

# 2. Regenerate all figures directly from verified CSV data
python scripts/render_figures.py
```

## Acknowledgments

Built on top of the [RoboTwin](https://github.com/TianxingChen/RoboTwin) dual-arm manipulation benchmark. All environment assets and official success criteria belong to RoboTwin.
