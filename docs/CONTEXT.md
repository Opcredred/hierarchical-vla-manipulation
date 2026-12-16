# CONTEXT: everything a new agent needs to know about this project (single file)

Last updated 2026-09-26 ~18:45 IST (13:15 UTC), through log Entry 42. This complements:
- `docs/HANDOFF.md`: operational procedures (restart, orchestrator semantics, pitfalls);
- `RESEARCH_LOG.md`: append-only chronological lab notebook, Entries 0–41; continue numbering at 42;
- `docs/DECISIONS.md`: decision register with approval status;
- `docs/EXPERIMENT_PLAN.md`: the approved plan;
- `docs/BASELINE_INVESTIGATION.md`: the baseline survey; §10 is the final set.

**Start with `docs/FUTURE_PLAN.md` (the complete takeover guide, Entry 44).** If this file and the log disagree, the log (newer entries) wins.

---

## 1. The people and the rules

- **The user is the PI** (student researcher). They want the research proposal
  `Copy of VLA_Hierarchial Proposal.pdf` executed faithfully and **everything documented** (log + per-file docs).
- **Non-negotiable working rules:**
  1. **Benchmark fidelity:** never swap CALVIN / RLBench / RoboTHOR(ALFRED) or change methodology (protocols,
     metrics, budgets, baselines, data) without the PI's approval. Investigate, then propose with a recommendation.
     (D0: a custom simulator was proposed on day 1 and REJECTED.)
  2. **Breadth-first** (D10): main comparison (hierarchical vs flat baselines, seed 0) on every benchmark first, then
     seeds / ablations / extra baselines.
  3. **Everything resumable** (D11) via ONE orchestrator; a stop, crash or new runtime must never lose finished work.
  4. **Report faithfully:** failures included, interim numbers labelled as interim.
  5. **Compute is finite:** Colab Pro 200 CU total (L4 ≈ 1.62 CU/h). Give cost estimates before expensive work.
  6. **Ask the PI** for real decisions as short multiple-choice questions; don't over-ask about trivia.
  7. **No Claude API inside the project** (D2).
- **The PI's style:** direct, casual, cost-conscious (they ended one Claude session because its context was too
  large). Keep updates concise.

## 2. The research (what is being tested)

- **Claim:** separating a *planner* (high-level, language) from an *executor* (low-level control) improves long-horizon,
  multi-step tasks versus single-module VLAs (RT-1/RT-2 style).
- **Planner** (`hvla/models/planner.py`):
  - Flan-T5-base, fine-tuned;
  - encoder input = 17 visual prefix tokens (frozen DINOv2 ViT-S of the current image, projected) +
    `instruction: … | completed: … | plan:`;
  - decodes `[PLAN] s1 [PLAN] s2 … [END]` (the remaining plan);
  - re-invoked closed-loop at t=0 and whenever the executor's `done` head fires (completed sub-goals are its memory);
  - ablation switches: use_vision, use_memory, plan_tokens.
- **Executor** (`hvla/models/executor.py`):
  - DINOv2 ViT-S/14 (partially fine-tuned) for static + gripper cameras, frozen MiniLM for the sub-goal text,
    4-layer fusion transformer;
  - heads: action chunk (CALVIN: 6 relative EE dims + gripper) and `done`.
  - **Flat baseline** = the SAME executor network given the full instruction (`--text-mode compound` on CALVIN,
    `instruction` on RLBench, `goal` on ALFRED).
  - RLBench / ALFRED variants: `rlbench_executor.py` (keyframe heatmap + depth + rotation bins, PerAct-style action
    space), `alfred_executor.py` (written by another session, unreviewed).
- **RT-1** (`hvla/models/rt1.py`): direct baseline, reimplemented on maruya24/pytorch_robotics_transformer @ 9c7057a
  (FiLM-EfficientNet-B3 + TokenLearner + transformer, 256-bin actions, official gin hyper-parameters).
- **Benchmarks and protocols:**
  - **CALVIN** D→D and ABC→D. Language windows only (D4). Official 1000 chains × 5 sub-tasks, EP_LEN 360.
    - **P1** = official protocol (one sub-task instruction at a time; official code, unmodified).
    - **P2** = compound instruction (the 5 validation sentences joined by ", then "; one reset per chain; the agent
      is never told a sub-task finished). **P2 is the proposal's multi-step test (A1).**
    - Metric: average completed chain length, SR@1..5, bootstrap CIs, paired tests.
  - **RLBench PerAct-18** (A4/A5): PerAct's fork, pre-generated data (100 train demos/task, 25 test episodes/task),
    keyframe action space via RLBench's motion planner, expert sub-goal breakdowns from keyframes + per-task templates
    (`hvla/rlbench/subgoals.py`, 99.6% coverage).
  - **ALFRED** (D6, A6): AI2-THOR 2.1.0, official valid_seen / valid_unseen protocol, frames re-rendered with the
    official replay. PDDL high-level actions = sub-goals. Plus a supplementary AI2-THOR 5.0 scripted suite
    (not started).
- **Plan metrics** (`hvla/eval/plan_metrics.py`): subgoal validity/recall, exact plan, parse rate, action validity,
  sequence validity, for initial and all re-plans.

## 3. History in brief (read the log for details)

| when | what |
|---|---|
| 09-24 (Entries 0–3) | Proposal review; a custom-simulator idea was rejected; feasibility on the laptop: all benchmarks run (WSL2) |
| 09-25 early (4–22) | PI decisions (D1–D11, A1–A7, B1–B7); CALVIN range-request fetcher; oracle labels (annotation/oracle version mismatch handled); models, eval harness (vectorised, proven equivalent); planner data from composed chains (A3); RT-1 reimpl.; RLBench keyframes/breakdowns; orchestrator |
| 09-25 (23–24) | Laptop incidents: C: full (pip cache 20.8 GB); WSL OOM from memory oversubscription |
| 09-25 (25–26) | PI: stop everything, move to **Colab Pro + 5 TB Drive** (D12–D15); code made platform-aware (`hvla/paths.py`) |
| 09-25 (27–31) | First Colab sessions via colab-mcp: setup validated; downloads (xet fix, HF token); PerAct kept as zips (D18); fixes for torch add-ons, EGL (NVIDIA), PyRep install hooks; CALVIN evals moved to one renderer (L4 NVIDIA EGL); RLBench pipeline validated |
| 09-25 (32–33) | **First results** (CALVIN D→D P2) |
| 09-25/26 (34–36) | Handoff docs; the Claude session ended; the next session's colab-mcp opened new tabs → F5 wiped the unsaved scratch notebook, runtime lost at 19:30 UTC; that session had also written an unreviewed ALFRED pipeline and recorded D19/D20 as approved (now PENDING, ALFRED jobs held); restart via the saved notebook |
| 09-26 (37–38) | Overnight: 5 jobs, then all training done; a CALVIN eval hung 2.6 h → stall watchdog |
| 09-26 (39–40) | That "hang" was a stale G: view (a correction); Xvfb killed by a notebook interrupt → setsid; P1 executor-only 1.920 > hierarchical 1.070 |
| 09-26 (41) | **Persistent colab bridge** (MCP server `colab`, independent of Claude sessions); notebook ported to tagged one-line cells; orchestrator in the background |
| 09-26 (42) | **RLBench diagnosis:** v1 harness bugs (OPENGL3 renderer; `get_task_descriptions()` re-runs init_episode) → protocol v2; recipe r2 (the CALVIN recipe's shift augmentation, PerAct collision labels) and r3 (patch-centre depth reference); orchestrator adoption-slot bug fixed |

## 4. Results so far (all seed 0; CALVIN = 1000 official chains; Colab L4 NVIDIA EGL renderer)

**CALVIN D→D** (avg completed length of 5; 95% CI):

| protocol | hierarchical | flat (same net) | RT-1 | executor-only (raw) |
|---|---|---|---|---|
| **P2** | **1.148** (1.068–1.228) | 0.125 (0.104–0.147) | 0.101 (0.081–0.122) | n/a |
| **P1** | 1.070 (0.992–1.147) | 0.598 (0.545–0.652) | 0.308 (0.272–0.345) | **1.920** (1.818–2.023) |

- SR@1..5:
  - P2 hierarchical .623/.274/.142/.076/.033; P2 flat .119/.006/0/0/0; P2 RT-1 .091/.010/0/0/0.
  - P1 hierarchical .595/.262/.131/.057/.025; P1 flat .417/.130/.039/.012/0.
- **P2 paired hierarchical − flat:** +1.023 (CI 0.941–1.105), Wilcoxon p = 1.4e-91. Hierarchical better on 571
  chains, equal on 393, worse on 36.
- **Planner-only D→D** (A2): all plan metrics 1.0.
  - **Caveat:** P2's instruction lists the sub-tasks in order, so on CALVIN the planner segments/paraphrase-maps
    rather than reasons (flagged to the PI; Entry 31).
  - In P2 closed loop: initial plans are perfect, re-plans only 45% exact / 71% recall. Hypothesis: false-positive
    `done`.
- **IMPORTANT (Entry 40): in P1 the executor alone (1.920) beats the hierarchical agent (1.070).** Leading
  hypothesis: false-positive `done` → the planner returns an empty plan → the agent stops trying, while the
  executor-only agent keeps acting for all 360 steps. To analyse before proposing any fix (a fix is a method
  change and needs the PI).
- **P1 caveats:** the environment already decomposes the task. The flat model was trained mostly on compound text
  and now gets single sentences; the executor-raw row is the cleaner P1 single-module comparison.
- **RT-1:** the loss is library-scaled (CE / ≈720; Entry 31). Val loss flat after 2k steps. Possibly under-trained;
  the budget follows the approved same-frames rule.

**CALVIN ABC→D** (seed 0, 1000 chains): planner-only: all plan metrics 1.0. **P2 hierarchical 0.789** (CI
0.719–0.859), SR@1..5 .460/.193/.084/.038/.014. **P2 flat 0.117** (CI 0.096–0.139). P2 RT-1 is running; P1 ×4 queued.

**RLBench PerAct-18** (seed 0, 18 tasks × 25 test episodes, mean success over tasks; Entry 42):

| run | success | note |
|---|---|---|
| protocol v1 (08:30–09:04 UTC) | flat 0.011, hier ~0.01 | **INVALID** (harness bugs), set aside |
| expert keyframe replay, v2 | **0.882** | harness ceiling; close_jar 0.00 (not solvable by keyframe replay) |
| r1 models, v2 | flat 0.080 / hier 0.071 | r1 = no augmentation, overfits (val patch accuracy 0.64) |
| r2 models, v2 | hier 0.118 / flat 0.100 | r2 = + label-consistent shift aug + PerAct collision labels |
| **r3 models, v2 (chosen on val)** | **hier 0.131 / flat 0.096** | r3 = r2 + depth reference at the patch centre; paired McNemar p = 0.037 (34 vs 18 discordant) |

- Selection rule (pre-registered): r2 vs r3 is chosen on held-out VALIDATION frames (>30 cm error rate, then the
  median error), not on test success.
- Per-frame diagnostics (test / val) are in `results/rlbench/diagnostics/report.json`: r2 median error 2.6 cm, but
  ~8% of frames > 30 cm, about half of those from the depth reference.

**Trained checkpoints (Drive `runs/`):**
- CALVIN D→D: `executor_D_s0/ckpt_40000.pt`, `planner_full_D_s0/ckpt_last.pt`, `flat_D_s0/ckpt_40000.pt`,
  `rt1_D_s0/ckpt_27000.pt`.
- CALVIN ABC→D: `executor_ABC_s0/ckpt_60000.pt`, `planner_full_ABC_s0/ckpt_last.pt`, `flat_ABC_s0/ckpt_60000.pt`,
  `rt1_ABC_s0/ckpt_40000.pt`.
- RLBench: r1 `runs/rlbench/{executor_s0,flat_s0}/ckpt_20000.pt`, r2 `runs/rlbench/{executor_r2_s0,flat_r2_s0}/`,
  r3 `runs/rlbench/{executor_r3_s0,flat_r3_s0}/` (training), planner `runs/rlbench/planner_s0/ckpt_last.pt`.

**Data prepared:**
- CALVIN D→D 3,135 shards / ABC→D 9,266, verified.
- RLBench keyframes: test 448 eps (2 skipped), train 1,787 eps (13 skipped), 42,627 transitions; store built.
- ALFRED json: 6,574 / 251 / 255 trajectories.

## 5. Current state (session end ~16:00 UTC 2026-09-26)

- **Runtime:** DISCONNECTED by the PI at ~16:00 UTC 2026-09-26 (Entry 44). Resume: `docs/FUTURE_PLAN.md` §3.2
  (bridge → bookmark URL → L4 → cells mount → setup_start → setup_status → orch_start).
- **Running at the stop (resume automatically):**
  - `train_rlbench_executor_r4_s0` and `train_rlbench_flat_r4_s0` (~step 6–7k of 20k, in parallel);
  - `eval_ABC_P2_rt1_s0`, `eval_ABC_P1_hierarchical_s0`.
- **Queued:** `eval_rlbench_{flat,hierarchical}_r4_s0`; `eval_ABC_P1_{flat,rt1,executor_raw}_s0`.
- **Held:** ALFRED (reviewed; D19/D20 approved; blocked by software rendering, FUTURE_PLAN Q1); `download_calvin_full`
  (D17).
- **Results since the last update:**
  - CALVIN ABC→D P2: hierarchical 0.789 / flat 0.117;
  - RLBench r3 (current, val-selected): hierarchical **0.131** / flat 0.096 (McNemar p = 0.037), ceiling 0.882;
  - r4 is pending the pre-registered val decision (FUTURE_PLAN §4.2).
- **CALVIN `done` analysis:** premature `done` ends 83.9% of P1 hierarchical chains (Entry 43).
- **Cost:** ≈ 48 CU used of 200. Finishing the queued stage 1 (without ALFRED) ≈ 15–16 CU.
- **Next priorities:** FUTURE_PLAN §10 (resume → r3/r4 val decision → ALFRED Q1 → Q2 done-head decision → stage-1 report).

## 6. Open issues / decisions waiting for the PI

1. **ALFRED** (Entry 43): D19 = both settings (g, s) and D20 = 40k × 64 APPROVED. The pipeline was reviewed, fixed and
   smoke-tested, but THOR renders in software on Colab (~3.7 s/frame), so the full render would take days. A
   GPU-backed X display (extracted NVIDIA 580.82.07 userspace) needs PI permission.
2. **ALFRED code review + smoke test** (render, store, planner_data, executor, trainer, eval, alfred_*.sh), then
   release the hold. `hvla/alfred/render.py` was validated on 1 trajectory on day 1, before the other session edited it.
3. **Harder CALVIN planner tests** (goal-only instructions; the −vision ablation shows whether the image is used):
   offered, not decided.
4. **RLBench training budget:** trainer default 20k × 32 for both arms; never formally decided (flagged).
4b. **RLBench model design (Entry 42):** after the harness/recipe fixes the models reach ~0.1 against a 0.88 ceiling.
    The remaining levers change the executor's inputs (depth / multi-view, as every strong RLBench method uses) or
    the budget: PI decision. Also: how to frame RLBench (2D executor; PerAct's 2D baselines ~0–2%).
5. **RT-1 budget/learning:** flag the flat val loss when reporting; any change needs approval.
6. **CALVIN `done` head (Entry 43 analysis):** premature `done` → `[END]` ends 83.9% of P1 and 36.4% of P2 hierarchical
   chains; fix options (a)–(d) in the log: a method change, PI decision.
7. **Stage 2+ (D10):** seeds 1–2 at 200 chains (A7 fallback), ablations (A2), proxies (SmolVLA, CLIP-RT after
   memory probes; B3 open), references, CALVIN→RLBench transfer test (D3), RLBench multi-step subset (A4b).
8. Full CALVIN zips (D15/D17) only on days without training (Drive ~750 GB/24 h quota).

## 7. Efficiency ideas (not yet done; propose before doing)

- The GPU idles while ~9 CALVIN evals queue on one cpu slot. Options:
  - a second CALVIN eval slot: 12 vCPU; one eval uses 4 procs × 4 envs;
  - start ALFRED rendering/training once approved (uses the idle GPU and prep slot);
  - start stage-2 training (seeds 1–2) on the idle GPU, if the PI wants it now.
- CALVIN evals cost ~2.5–3.5 h each; about 80% of the remaining CALVIN budget is evaluation.

## 8. How things run (short; details in HANDOFF §2–§3, §9)

- **Laptop** `D:\VLA-`: edit code, then `powershell -File D:\VLA-\scripts\sync_code_to_drive.ps1` (mirrors hvla,
  scripts, colab, docs + README + log to `G:\My Drive\VLA-project\repo`).
- **Colab (since Entry 41):** agents drive the SAVED notebook `repo/colab/VLA_colab.ipynb` through the persistent
  **colab bridge** (MCP server `colab`, `D:\VLA-\colab_bridge`, HANDOFF §2): `colab_status` → (`colab_connect`) →
  `colab_run`. It is independent of Claude sessions. The notebook's cells are tagged one-liners: mount, setup_start,
  setup_status, orch_start, status, refresh_code, orch_stop, scratch (see `colab/nb.py`). The orchestrator runs in the
  background; the bridge's 20-min status tick is the keep-alive. The laptop must stay awake with the tab open.
- **Live code update:** `sync_code_to_drive.ps1`, then run the `refresh_code` cell.
- **Monitoring without Colab access:** read `G:\My Drive\VLA-project\runs\orchestrator\state_gpu-cpu-prep-net.json`
  (rewritten every 30 s) and `orchestrator.log`; check new-file timestamps (checkpoints, chains files). Appended logs
  sync lazily to G:. **Colab times are UTC; the laptop is IST (UTC+5:30).**
- The old per-session **colab-mcp** is retired (it tied the tab to one session and once wiped an unsaved notebook).
  Never run `du`/`find` over Drive from a cell: it can block the kernel for more than 30 min.
- **Never diagnose a hung job from the laptop's G: view** (Entry 39): appended files and folder listings there can
  lag by HOURS. A healthy eval once looked like 0 chains and was killed at 92%. Verify on Colab (`recover.py`
  prints process states + worker log tails). Only `state_*.json` (replaced whole) is reliable on G:.
- A notebook **Interrupt execution** kills processes started from the notebook (it killed Xvfb once);
  `colab/ensure_display.sh` restarts Xvfb in its own session. Job processes survive (own sessions).

## 9. Code map (most important files)

| path | role |
|---|---|
| `hvla/paths.py` | all paths; auto-detects windows / wsl / colab |
| `hvla/orchestrate/run.py` | resumable scheduler: slots gpu/cpu/prep/net, done-artefacts, retries, hold/reset, session-local re-staging, **stall watchdog** |
| `hvla/orchestrate/jobs.py` | job registry: data_jobs, rlbench_prep, calvin_main(D/ABC), rlbench_main, alfred_main (Colab), calvin_full_downloads; add_heartbeats |
| `hvla/models/*` | planner, executor, rlbench_executor, alfred_executor (unreviewed), rt1, vision (DINOv2), text (MiniLM) |
| `hvla/train/*` | train_executor (CALVIN executor/flat), train_planner (all benchmarks), train_rt1, train_rlbench_executor, train_alfred_executor (unreviewed) |
| `hvla/eval/*` | calvin_eval (P1/P2 + merge), calvin_vec_eval (K envs/process), calvin_policies, calvin_planner_agent, calvin_planner_only, plan_metrics, rlbench_eval (protocol v2, `--agent expert` harness check), alfred_eval (unreviewed) |
| `hvla/tools/diag_rlbench.py` | RLBench diagnostics: label round trip, per-frame model errors (test/val/train), expert replay, live-vs-stored frames (Entry 42) |
| `hvla/rlbench/coll_labels.py` | PerAct-convention ignore-collisions labels → `coll_kfm1.npy` next to the store |
| `colab_bridge/` | persistent Claude↔Colab MCP bridge (`bridge.py`, `cli.py`, start/stop scripts, README) |
| `colab/nb.py` | notebook helpers behind the tagged cells (setup/orchestrator in the background, status + auto-release) |
| `hvla/calvin/*` | sim, symbolic (official condition model), labels (oracle completion frames), compose_chains (planner data, A3) |
| `hvla/rlbench/*` | keyframes (PerAct heuristic), subgoals (templates), build_dataset, geometry, planner_data |
| `hvla/alfred/*` | render (official replay, A6), common/store/planner_data (unreviewed) |
| `hvla/data/*` | calvin_fetch (range-request fetcher), calvin_shards, calvin_dataset, rlbench_dataset (memmap store), planner_features |
| `colab/*` | setup.sh, build_env.sh, env.sh, vars.sh, stage_fast.sh, stage_peract.sh, prep_rlbench.sh, calvin_vec_eval.sh, rlbench_eval.sh, alfred_*.sh (unreviewed), keepalive.py, recover.py, VLA_colab.ipynb |
| `scripts/sync_code_to_drive.ps1` | code → Drive mirror |

## 10. Key facts for sanity checks

- **Library pins:**
  - training Python (Colab 3.13): torch 2.14.0+cu126, torchvision 0.29.0, transformers 5.17.0;
  - simulator envs py3.8: torch 2.4.1+cu121, transformers 4.46.3; env cache key `f004372a` (md5 of build_env.sh).
- **Third-party commits:** calvin fa03f01, PyRep 8f420be, RLBench_peract ad99195, alfred f91f4c0,
  pytorch_robotics_transformer 9c7057a; CoppeliaSim 4.1.0 Ubuntu 20.04.
- **L4 throughput:**
  - executor 330–400 samples/s; RT-1 34–40 seq/s; planner 1.65 it/s;
  - CALVIN eval 4×4 envs: 33–50 s/chain/worker;
  - RLBench training 20k steps ≈ 36 min.
- **Budgets:**
  - CALVIN executor/flat 40k (D) / 60k (ABC) steps × 64; RT-1 27k / 40k; planner 3 epochs;
  - RLBench 20k × 32 (not formally decided).
