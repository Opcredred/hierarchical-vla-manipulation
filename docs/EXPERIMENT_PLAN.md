# Experiment Plan (draft v1, 2026-09-25): awaiting PI approval of §9

This plan turns the proposal into concrete experiments on the approved benchmarks
(docs/DECISIONS.md). Items marked **[APPROVAL]** are choices the proposal leaves open or
that interpret it; they are collected in §9 with a recommendation each. Nothing marked
[APPROVAL] is treated as final until the PI approves it.

---

## 1. Proposal → experiment mapping

| Proposal item | Implementation | Where |
|---------------|----------------|-------|
| O1 Hierarchical architecture: planner transformer + executor ViT, explicitly separated | Two separately trained modules. Their only interface is **text sub-goals** (plus the shared camera image). Same design on every benchmark. | §2 |
| O2 "PLAN" token prefixes; "prompting the model each step to enter planning mode … documenting reasoning as it progresses" | Planner targets are `[PLAN] <subgoal> [PLAN] <subgoal> … [END]` (Wang et al. 2023 planning tokens). The planner is **re-invoked closed-loop** whenever the executor reports a sub-goal done (or times out), with the list of completed sub-goals as its written memory. | §2.1 |
| O3 Multi-step tasks (≥2 steps), task completion, time-to-completion, avg correct steps | CALVIN 5-task chains; RLBench multi-step tasks; ALFRED; scripted THOR suite | §3–§5 |
| O3 Plan accuracy: subgoal / sequence / action validity | Computed against **benchmark-native expert breakdowns**: CALVIN chain ground truth + CALVIN's own symbolic pre/post-conditions (`multistep_sequences.py`), ALFRED PDDL plans, RLBench keyframe-segmented breakdowns | §6 |
| O3 Generalization "over runs"; vs RT-1/RT-2-style single-module baselines "over time" | CALVIN ABC→D (unseen scene), ALFRED valid-unseen + kitchen→bathroom split, THOR kitchen→bathroom; learning curves (success vs training steps) for the main model and direct baselines | §3–§5, §8 |
| Ablations: full, planner-only, executor-only, planner ± memory, planner ± vision | §7 (two interpretations need approval) | §7 |
| Baselines RT-1/RT-2, PaLM-E, CLIP-RT | Being investigated (`docs/BASELINE_INVESTIGATION.md`); direct / proxy / reference kept separate; no RT-2/PaLM-E claims | §8 |
| Data: CALVIN demos; sims RLBench + RoboTHOR | CALVIN D→D + ABC→D language windows (downloading); RLBench demos; ALFRED + AI2-THOR 5.0 scripted suite | §3–§5 |
| "modules are fine-tuned, not trained from scratch" | Planner = pretrained seq2seq LM, fine-tuned; executor = pretrained ViT, fine-tuned | §2 |
| Approved D3: per-benchmark executor training + CALVIN-only transfer test | §3.5 | §3.5 |

---

## 2. Shared method (same recipe on every benchmark)

### 2.1 Planner (high-level)
- **Backbone**: pretrained encoder-decoder LM, **Flan-T5-base (248M)** by default (Flan-T5-small, 77M, if memory or time requires). Fine-tuned in bf16 on the 6 GB GPU.
- **Inputs**: (i) the full task instruction; (ii) **visual tokens**: the current camera image encoded by a frozen pretrained vision encoder (same family as the executor's), projected into the T5 encoder as a prefix (PaLM-E-style "multimodal sentence"); (iii) **memory**: the text list of sub-goals completed so far.
- **Output**: `[PLAN] s1 [PLAN] s2 … [END]`, the *remaining* plan. The first sub-goal is sent to the executor.
- **Closed loop** ("enter planning mode each step"): called at t=0 and again each time the executor's `done` head fires or a sub-goal times out. On a timeout the sub-goal is *not* added to memory, so the planner can re-plan after failures.
- Sub-goal vocabulary is benchmark-native: CALVIN's 34 task names as phrases; ALFRED's PDDL high-level actions with arguments; RLBench keyframe-segment templates.

### 2.2 Executor (low-level)
- **Backbone**: pretrained ViT (default **DINOv2 ViT-S/14** or CLIP ViT-B/16; decided by a small pilot on CALVIN val). Fine-tuned; LoRA if full fine-tuning doesn't fit.
- **Inputs**: static camera (+ wrist/gripper camera where the benchmark has one), proprioception, sub-goal text (frozen pretrained text encoder; FiLM + cross-attention conditioning).
- **Outputs**: benchmark action space (CALVIN: 7-D relative EE action with short action chunks; RLBench: next keyframe EE pose + gripper, executed by RLBench's motion planner as in PerAct/RVT; THOR: discrete navigation/interaction actions + interaction point/mask) plus a **`done` head** (sub-goal complete) that triggers re-planning.

### 2.3 Training data for the planner
Planner supervision comes from each benchmark's expert breakdowns (§3–§5). **No LLM or hand-written plans**, except the RLBench templates in §4.

---

## 3. CALVIN

### 3.1 Data (approved D4)
Language-annotated windows of D→D (5,124 train / 1,011 val) and ABC→D (17,870 train). 34 tasks. Each window (~65 frames) is one sub-task with its language annotation. The **executor** trains on (frames, annotation) pairs.

### 3.2 Planner training data **[APPROVAL A3]**
Natural multi-step chains in the play data are rare (measured: D→D, gap ≤ 64 frames: 906 chains of ≥2, 214 of ≥3, 10 of ≥5). Proposal-consistent way to get supervision:
- **Real consecutive chains**: consecutive annotated windows in the same play episode (gap ≤ 64 frames). The image at each window start shows the true state after the previous sub-tasks.
- **Composed chains**: for a real window of task T_k (real start image), build a compound instruction T_1 … T_n. The other tasks are sampled with **CALVIN's own symbolic model** so the chain is feasible (unique task categories, as in the official generator). Their phrasing comes from *training* annotations of those tasks. The target is the remaining plan, and memory is T_1…T_{k-1}.
- Evaluation phrasings (`new_playtable_validation.yaml`) are **never** used in training.

### 3.3 Evaluation protocols **[APPROVAL A1]**
The official CALVIN protocol gives the agent **one sub-task instruction at a time** (and resets the policy between sub-tasks). The environment therefore already does the decomposition, and a planner has nothing to decide. The proposal's test ("tasks that require 2 or more sequential steps, ex. 'open bottle, then pour water'") needs the *whole* task up front. Proposed:
- **P1: standard CALVIN** (unchanged official code): for comparability with the literature and reference checkpoints. All models.
- **P2: compound-instruction CALVIN** (the proposal's multi-step test): the same official 1000 chains, initial states, oracle and 360-step-per-sub-task budget. But the agent receives **one instruction for the whole 5-step chain** (the five official validation sentences joined with "then"), is reset only once per chain, and is **never told** when a sub-task has been completed. It must track progress itself. The chain score is the number of consecutive sub-tasks the oracle confirms (same as P1).
- Sizes (approved D7): 1000 chains for main model and baselines, 200 chains for ablations (labelled partial).

### 3.4 Splits
D→D (same scene) and ABC→D (unseen scene D; CALVIN's generalization test).

### 3.5 Transfer test (approved D3)
The CALVIN-trained model is evaluated zero-shot on RLBench, with the executor's relative EE actions mapped to RLBench's delta-EE action mode. On THOR only the **planner** can transfer (the action spaces are incompatible), so THOR reports planner-level plan metrics only. Expected ≈0% task success on RLBench; reported as such.

---

## 4. RLBench **[APPROVAL A4, A5]**
- **Task set**: RLBench has no official "multi-step" split. Options:
  (a) **PerAct-18**, the de-facto standard multi-task set. Comparable with reference checkpoints (PerAct, RVT-2, 3D Diffuser Actor). Needs **PerAct's RLBench fork**, because 3 of the 18 tasks (`slide_block_to_color_target`, `sweep_to_dustpan_of_size`, `place_wine_at_rack_location`) are not in upstream RLBench. Only some tasks are multi-step (stack_blocks, stack_cups, place_cups, put_item_in_drawer, push_buttons, …).
  (b) A **multi-step subset** from upstream RLBench (e.g. put_all_groceries_in_cupboard, setup_chess, block_pyramid, set_the_table, stack_blocks, stack_cups, put_item_in_drawer, take_item_out_of_drawer, put_bottle_in_fridge, slide_cabinet_open_and_place_cups, push_buttons, empty_dishwasher).
  Recommendation: **(a) as the main, comparable RLBench result + (b)'s multi-step subset reported separately**, if compute allows.
- **Demonstrations**: PerAct-18 pre-generated train/val/test data (HF `hqfang/rlbench-18-tasks`, 118 GB, now fits on the SSD) *or* local generation (100 demos/task ≈ 4–15 h with 4 parallel CoppeliaSim workers; long tasks ~6 min/demo).
- **Action space**: keyframe EE pose + gripper via RLBench's planner (as all modern RLBench methods). Per-step joint control is known to fail on RLBench.
- **Expert breakdowns**: keyframes (gripper open/close + zero-velocity points, as in PerAct) segment each demo into sub-goals. Each segment gets a sub-goal phrase from **per-task templates written from the task's own variation description** (e.g. `stack_blocks` → "pick up the red block", "place it on the stack"). These are the "expert-made task break-downs" of the proposal; templates will be listed in the repo for review.
- **Eval**: standard 25 episodes/task (PerAct protocol), success rate; plus the plan metrics.

## 5. THOR (approved D6: ALFRED = benchmark; scripted suite = supplementary, separate)

### 5.1 ALFRED (established benchmark) **[APPROVAL A6]**
- Simulator AI2-THOR **2.1.0** (feasibility test running; see research log).
- Data: `json_2.1.0` (36 MB: instructions, PDDL high-level plans, expert low-level actions). Raw frames either re-rendered with ALFRED's official `augment_trajectories.py` (replays expert actions in THOR) or taken from `full_2.1.0` (116 GB). Recommendation: **re-render** (smaller, any resolution, official tool).
- Planner sub-goals = ALFRED's PDDL high-level actions (GotoLocation, PickupObject, PutObject, …). The executor produces ALFRED's low-level actions and **interaction masks**. Mask prediction is a required ALFRED component; the executor gets a mask head.
- Eval: official `valid_seen` / `valid_unseen` with the official metrics (SR, GC, PLW-SR, max_steps=1000, max_fails=10). The ALFRED test leaderboard was deprecated in Apr 2025 (email submission only).
- Kitchen→bathroom generalization (proposal's example): additional run trained on kitchen floor plans only, evaluated on bathroom floor plans. Reported separately from the standard splits.

### 5.2 Scripted AI2-THOR 5.0 suite (controlled supplementary; never substitutes for 5.1)
- RoboTHOR apartments (full-room navigation + object tasks, as in the proposal) and iTHOR kitchens (train) → bathrooms (test).
- Multi-step tasks from templates; experts from THOR metadata + `GetShortestPath`; exact breakdowns known.
- Results are reported in a separate table with a documented list of differences from ALFRED (simulator version, task source, demonstrations, protocol).

---

## 6. Metrics (precise definitions)
- **Task success rate (SR)**: fraction of episodes/chains fully completed. CALVIN also reports success at 1…5 sub-tasks and **average chain length** = the proposal's "average number of correct steps executed properly".
- **Time-to-completion**: environment steps (and wall-clock) to finish each completed sub-task / task, reported on successful episodes only.
- **Subgoal validity**: % of planner-generated sub-goals that match the expert breakdown (multiset precision; recall reported alongside).
- **Sequence validity**: % of generated plans whose order is logically valid. Each step's preconditions hold in sequence under the benchmark's symbolic model (CALVIN `tasks` conditions; ALFRED PDDL; RLBench template order).
- **Action validity**: % of generated sub-goals that are executable skills: parse into the benchmark's sub-goal vocabulary, refer to existing objects, and satisfy their preconditions in the current symbolic state.
- Plan metrics are computed for both the initial plan (t=0) and every closed-loop re-plan.
- **Statistics**: mean ± std over training seeds; 95% bootstrap CIs over chains/episodes; paired tests between models on the same chains.

## 7. Ablations **[APPROVAL A2]**
| Ablation | Definition |
|----------|------------|
| Full hierarchical | §2 (planner with vision + memory + PLAN tokens, closed-loop) |
| **Executor-only** | Executor architecture given the **raw full instruction** (no planner), trained end-to-end on the same data. The "single-module" condition. |
| **Planner-only** | Proposed interpretation: the planner's plans are scored with the plan metrics and, where a scripted low-level controller exists (THOR via metadata), executed by it. This isolates planning quality from control. On CALVIN/RLBench (no scripted skills), plan metrics only. |
| Planner − memory | Planner without the completed-sub-goal list |
| Planner − vision | Planner without visual tokens (text only) |
| *(added, optional)* − PLAN tokens | Plain separators instead of `[PLAN]`; tests O2 directly |
| *(added, optional)* open-loop | Plan once at t=0, no re-planning; tests "planning at each step" |
| *(added, optional)* single-module + PLAN tokens | One network that emits the plan and then acts; tests "explicit separation" (O1 / novelty claim) |

## 8. Baselines
Pending `docs/BASELINE_INVESTIGATION.md`. Final table separates **direct** (trained by us on our data, same protocol), **proxy** (open stand-ins, e.g. for RT-2-class models, trained by us), and **reference** (published checkpoints/numbers). No RT-2/PaLM-E claims.

## 9. Decisions needed from the PI
| ID | Question | Recommendation |
|----|----------|----------------|
| A1 | CALVIN protocols: standard P1 **and** compound-instruction P2? | Both. P2 is the proposal's test; P1 gives comparability |
| A2 | Interpretation of "planner-only"/"executor-only"; include the optional added ablations? | As in §7; add "− PLAN tokens" and "single-module + PLAN tokens" (they test O1/O2 directly); open-loop if compute allows |
| A3 | CALVIN planner supervision from real + composed chains (§3.2) | Yes |
| A4 | RLBench task set | PerAct-18 (main) + multi-step subset (separate) |
| A5 | RLBench demos: download PerAct data (118 GB) vs generate locally | Download (standard data, saves ~10 h of generation) |
| A6 | ALFRED frames: re-render with official script vs 116 GB download | Re-render |
| A7 | Seeds: 3 training seeds for main model + direct baselines (CALVIN P2 1000 chains each), 1 seed for ablations (200 chains) | Yes, if the measured eval cost allows; otherwise 3 seeds at 200 chains + 1 seed at 1000 |

## Changes since approval (see docs/DECISIONS.md; details in RESEARCH_LOG)
- **D19/D20** (2026-09-26): ALFRED is run in BOTH language settings, goal-only (g) and step-by-step (s), reported
  separately; 40k × 64 for executor and flat. One sub-goal executor is shared by both settings.
- **D22–D25** (RLBench, PI to review):
  - protocol v2 (PerAct's renderer; no second `init_episode`);
  - recipes r2 (the CALVIN recipe's shift augmentation + PerAct collision labels), r3 (patch-centre depth reference)
    and r4 (XYZ depth input, patch-conditioned heads, workspace-bounded decoding);
  - recipe selection on held-out validation frames by pre-registered rules.
- **Open method questions:** see `docs/FUTURE_PLAN.md` §5 (Q2: CALVIN `done` head; Q3: harder planner tests; Q4:
  RLBench budget).
