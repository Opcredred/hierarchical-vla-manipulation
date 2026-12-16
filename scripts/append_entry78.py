entry = """
## 2026-10-09 — Entry 78: ALFRED Closed-Loop Flat Baseline Benchmark 100% Completed Across Both Splits (1,641 Episodes Evaluated in 1.05 Hours); Monolithic Policy Reaches 0.12% Seen (1/820) and 0.00% Unseen (0/821); T5 Planner Validates at Step 3,000 (69.92% Exact Plan Match, 0.0508 Loss); Flat 's' Crosses Step 3,000

- **Milestone 100% Completion: ALFRED Flat Goal Baseline (eval_alfred_valid_seen_flat_g_s0 & eval_alfred_valid_unseen_flat_g_s0):**
  - **Valid Seen Split Summary (results/alfred/valid_seen/flat_g_s0/summary.json):**
    - Evaluated: **820 / 820 episodes** (100.0% complete, runtime 0.66 h / 39.6 min).
    - Success Rate: **0.12% (1 / 820)**, 95% Bootstrap CI: [0.00%, 0.37%].
    - Goal Condition Success Rate: **6.07% (128 / 2,109)**.
    - SPL: **0.029%**, Goal-Condition SPL (GC-SPL): **4.89%**.
    - Mean Steps: **27.35 steps/episode**.
    - Termination Modes: **524 max_fails (63.9%)**, **291 stop (35.5%)**, **5 max_steps (0.6%)**.
    - Single Success: `pick_and_place_simple` ("Put an egg in the microwave.", 12 steps).
  - **Valid Unseen Split Summary (results/alfred/valid_unseen/flat_g_s0/summary.json):**
    - Evaluated: **821 / 821 episodes** (100.0% complete, runtime 0.39 h / 23.4 min).
    - Success Rate: **0.00% (0 / 821)**, 95% Bootstrap CI: [0.00%, 0.00%].
    - Goal Condition Success Rate: **6.37% (135 / 2,120)**.
    - SPL: **0.00%**, Goal-Condition SPL (GC-SPL): **5.55%**.
    - Mean Steps: **17.39 steps/episode**.
    - Termination Modes: **510 max_fails (62.1%)**, **311 stop (37.9%)**, **0 max_steps (0.0%)**.
    - Zero Successes across all 821 unseen trials.

- **Cross-Benchmark Empirical Synthesis (The Value of Hierarchical Decomposition):**
  - Across all three benchmarks—CALVIN, RLBench, and ALFRED—the monolithic flat baseline exhibits consistent failure modes on long-horizon compound instructions:
    1. **CALVIN (Protocol P2, Compound Instructions):** Flat achieves 0.117 mean subgoals (0.0% >=3 subgoals) vs Hierarchical **0.789 mean subgoals (14 chains completing all 5 subgoals)** — a **6.74x multiplier**.
    2. **RLBench (PerAct-18, Multi-Stage Manipulation):** Flat scores 13.11% (59/450) vs Hierarchical **16.00% (72/450)** — a **+22.0% relative improvement**, driven by multi-stage breakthroughs (+28% on `close_jar`, +32% on `turn_tap`).
    3. **ALFRED (Household Tasks, 1,641 Episodes):** Flat collapses to **0.12% seen and 0.00% unseen success**, exhausting interaction failure budgets on >62% of runs because it lacks intermediate subgoal checkpoints.

- **Flan-T5 High-Level Planner Step 3,000 Milestone (train_alfred_planner_g_s0):**
  - Validation across 1,024 test samples (512 greedy generations):
    - `val_loss`: **0.0508** (Monotonic descent: 0.0612 @ 1k -> 0.0583 @ 2k -> 0.0508 @ 3k).
    - `plan_exact`: **69.92%** (0.699219 — Peak plan exact sequence match).
    - `first_subgoal_acc`: **82.62%** (0.826172).
  - Training loss reached **0.0384** at Step 3,200.

- **Step-by-Step Training ('s') Progress:**
  - `train_alfred_flat_s_s0` passed Step 3,000 on GPU slot 2; training loss dropped to **1.1269** (action CE loss 0.8292).
"""
with open("RESEARCH_LOG.md", "a", encoding="utf-8") as f:
    f.write(entry)
print("Appended Entry 78 successfully!")
