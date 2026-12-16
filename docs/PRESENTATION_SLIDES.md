# Conference Presentation: Hierarchical VLA Architecture
**Title**: Enhancing Long-Horizon Reasoning and Planning in Vision-Language-Action Models via Hierarchical Planner-Executor Architecture  
**Venue**: CoRL / NeurIPS / RSS / ICRA  
**Companion File**: [`docs/slides.tex`](file:///d:/VLA-/docs/slides.tex) (LaTeX Beamer source)  
**Date**: November 2026  

---

<!-- slide -->
# Slide 1: Title Slide
### Enhancing Long-Horizon Reasoning and Planning in Vision-Language-Action Models via Hierarchical Planner-Executor Architecture
**Empirical Evaluation, Multi-Benchmark Ground Truth, and Mechanistic Insights**

- **Author**: Dhruvin Bhandari (Sole Author · Independent Researcher, Ahmedabad, Gujarat, India · ORCID: 0009-0001-6706-5795)
- **Evaluation Coverage**: 28,564 Closed-Loop Policy Rollouts (31,014 Total Evaluated Rollouts across RLBench, CALVIN, and ALFRED)
- **Code & Data**: https://github.com/Opcredred/hierarchical-vla-manipulation

---

<!-- slide -->
# Slide 2: The Long-Horizon Manipulation Challenge
### The Promise of Monolithic VLAs
- Direct end-to-end mapping from images and task instructions to continuous actions (RT-1, RT-2, OpenVLA).
- Strong single-stage generalization and visual grounding.

### Three Catastrophic Failure Modes
1. **Compounding Spatial Drift**: Minor kinematic execution errors compound across extended horizons.
2. **Linguistic Distractor Interference**: Under compound, multi-sentence instructions, attention drifts to inactive clauses.
3. **Absence of State Registers**: Monolithic networks lack an explicit memory of completed sub-tasks.

> **Core Research Question**:  
> *Can decoupling high-level semantic sub-goal reasoning from low-level closed-loop visuomotor control resolve long-horizon compounding failure across diverse robotic manipulation benchmarks?*

---

<!-- slide -->
# Slide 3: Hierarchical Planner-Executor Architecture

### 1. Semantic Planner ($\mathcal{P}_\theta$)
- **Backbone**: Pretrained Flan-T5-base with frozen DINOv2 ViT-S/14 visual prefix.
- **State Memory**: Conditioned on global task instruction $I$ and history of completed sub-goals $\mathcal{M}_t = (s_1, \dots, s_{k-1})$.
- **Output**: Emits structured sub-goal plan $\mathtt{[PLAN]} \, s_k \, \mathtt{[PLAN]} \, s_{k+1} \dots \mathtt{[END]}$.

### 2. Visuomotor Executor ($\mathcal{E}_\phi$)
- **Backbone**: DINOv2 ViT-S/14 visual encoder + MiniLM text encoder + 4-layer Fusion Transformer.
- **Local Focus**: Conditioned strictly on the *active* sub-goal $s_k$.
- **Action & Termination**: Predicts continuous/discrete actions $\mathbf{a}_t$, $16 \times 16$ interaction masks, and calibrated termination probability $p_t^{\text{done}} \in [0, 1]$.

---

<!-- slide -->
# Slide 4: RLBench PerAct-18 Results (3-Seed Replication)

### PerAct-18 Benchmark (Recipe r4 Across Seeds $s_0, s_1, s_2$, $N=1,350$ Episodes/Arm)
- **3-Seed Macro Success Rate**:
  - **Hierarchical (Ours)**: **17.33% ± 1.24%** (234 / 1,350)
  - **Flat Baseline**: **13.48% ± 1.27%** (182 / 1,350)
  - **3-Seed Lead**: **+3.85 ± 1.86 pp (+28.59% relative)**
  - **Consistent Across Every Seed**: $s_0$: 16.00% vs 13.11% ($+2.89$ pp); $s_1$: 17.56% vs 14.89% ($+2.67$ pp); $s_2$: 18.44% vs 12.44% ($+6.00$ pp).
  - **Statistical Significance**: Pooled 1,350-episode $z = 2.77, p = 0.0056$ ($p < 0.01$); paired $t = 3.58$ (one-sided $p = 0.035$; single-seed $s_0$ alone is $z = 1.23, p = 0.22$).

### Multi-Stage Sequential Task Gains (3-Seed Mean ± SD)
- `turn_tap`: **80.0% ± 8.0%** vs **50.7% ± 10.1%** (+29.3 pp).
- `close_jar`: **25.3% ± 8.3%** vs **6.7% ± 6.1%** (+18.7 pp; open-loop keyframe oracle scores 0.0% due to thread physics).
- `meat_off_grill`: **20.0% ± 4.0%** vs **8.0% ± 4.0%** (+12.0 pp).
- `push_buttons`: **61.3% ± 12.2%** vs **54.7% ± 2.3%** (+6.7 pp); `slide_block`: **53.3% ± 4.6%** vs **46.7% ± 2.3%** (+6.7 pp).

---

<!-- slide -->
# Slide 5: CALVIN Benchmark (16,600 Multi-Step Chains & Ablations)

### Protocol P2: Compound Multi-Step Instructions (1,000 Chains/Arm)
- **CALVIN Split ABC $\rightarrow$ D**:
  - Hierarchical (Default Gate): **0.789 ± 0.070*** vs Flat **0.117 ± 0.022*** (**$6.74\times$ lead**, **$24.1\times$ at $\ge 2$** [19.3% vs 0.8%]).
- **CALVIN Split D $\rightarrow$ D & Termination-Gate Calibration**:
  - **Hierarchical (Calibrated Gate, $\tau=0.85$, patience 5, $\text{min\_steps}=25$)**: **1.572 ± 0.093*** (+36.9% over Default Gate's **1.148 ± 0.080***), solving **70 full 5/5 chains** with a **$12.58\times$ overall lead** and **$68.7\times$ lead at $\ge 2$** (41.2% vs 0.6% Flat).
  - Under Protocol P1, Calibrated Gate reaches **1.502 ± 0.092*** (+40.4% over Default 1.070), closing **50.8% of the gap** to the 1.920 oracle-subgoal ceiling.

### Planner Component Ablations (Split D, 3 Epochs, 200 P2 Chains)
- **$-$Memory ($\mathcal{M}_t$ removed)**: Offline exact-plan match drops **$-$41.21 pp** (100.0% $\to$ **58.79%**), and closed-loop $\ge 2$ chaining collapses from 27.4% to **2.0%** (**0.745** mean subgoals).
- **$-$Vision & $-$Plan Tokens**: Both retain **1.065 ± 0.180** on CALVIN P2 because all 5 subtasks are explicitly enumerated in the instruction text.

---

<!-- slide -->
# Slide 6: ALFRED Benchmark (All 8 Seen/Unseen `g` & `s` Arms Completed)

### Offline Convergence at Completed Step 40,000 (18,774 Validation Frames)
- **Subgoal Executor (PDDL)**: **85.65% action acc**, 0.7380 val loss, **77.00% mask hit**.
- **Flat Goal (`g`, Step 40k)** vs **Flat Step (`s`, Step 40k)**: **78.20%** vs **78.34%** (+0.15 pp — **Natural Language Step Parity Trap**).
- **Planner Step (`s`, Step 14,379)**: Boosts exact-plan accuracy from **71.09% (`g`) to 89.65% (`s`) (+18.56 pp)**.

### Closed-Loop Rollouts (6,564 Episodes Across 8 Completed Arms)
- **Valid Seen (`g` & `s`, 820 eps each)**:
  - `g`: **6.31%** vs 6.07% Micro GC-SR (0.12% SR; Hierarchical solves 4-stage `pick_clean_then_place`).
  - `s`: **6.59%** vs 6.54% Micro GC-SR (0.49% SR; **Hierarchical solves 3 full 4-stage `pick_clean_then_place` episodes [2.68% SR]** vs 0 for Flat Step).
- **Valid Unseen (`g` & `s`, 821 eps each)**:
  - `g`: **6.42%** vs 6.37% Micro GC-SR, **tripling horizon engagement ($3.55\times$, 61.69 vs 17.39 steps)**.
  - `s`: **7.08% vs 6.84% Micro GC-SR** (**highest unseen GC-SR across all models**, **75.03% initial exact-plan match**, $6\times$ lead on `pick_two_obj_and_place`).

---

<!-- slide -->
# Slide 7: Mechanistic Insights: Where Do VLAs Fail & Succeed?

### 1. Resolving the Done-Head Premature Termination Trap
- In CALVIN P1, default $\tau_{\text{done}}=0.5$ fired prematurely before physical contact finished (1.070 vs 1.920 oracle).
- Adding temporal hysteresis ($\tau_{\text{done}}=0.85$, patience 5, $\text{min\_steps}=25$) jumps P1 to **1.502 (+40.4%)** and P2 to **1.572 (+36.9%, 70 full 5/5 chains)** without retraining.

### 2. The Natural Language Step Parity Trap vs. Planner Gain
- Feedforward monolithic policies cannot track which clause of a step-by-step prompt is active (**78.34% `s` vs 78.20% `g`** at Step 40,000).
- Routing the same step-by-step text to the modular Flan-T5 planner yields **+18.56 pp exact-plan accuracy (89.65%)** and **7.08% Unseen GC-SR**.

### 3. The Physical Affordance Bottleneck
- Over **84%** of ALFRED terminations are `max_fails` from 2D-to-3D depth unprojection and tight collision meshes, isolating physical affordance compliance as the next frontier.

---

<!-- slide -->
# Slide 8: Conclusions & Strategic Takeaways

### Core Contributions
1. **Multi-Seed & Tri-Benchmark Validation**: **+3.85 ± 1.86 pp (+28.6%, $p=0.0056$)** across 3 seeds on RLBench, **$6.74\times$ to $12.58\times$** on CALVIN P2 (up to **1.572 subgoals** and **$68.7\times$ at $\ge 2$**), and **consistent Micro GC-SR leads across all 4 Seen/Unseen `g` & `s` ALFRED tracks**.
2. **Mechanistic Clarity**: Proved the necessity of completed-subgoal memory ($\mathcal{M}_t$), calibrated termination gating, and modular state isolation over prompt engineering.
3. **100% Reproducible Ground Truth**: **28,564 closed-loop policy rollouts** verified from raw JSONL logs in ~15 seconds on local CPU via `scripts/audit/run_all_audits.py`.

---
*VLA Hierarchical Planner-Executor Project · November 2026*
