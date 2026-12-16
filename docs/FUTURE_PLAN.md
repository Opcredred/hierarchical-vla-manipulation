# FUTURE_PLAN: the complete takeover guide (plan, state, open questions, problems, how-to)

Written 2026-09-26 ~21:30 IST (16:00 UTC), at the end of the day-2 Claude session (RESEARCH_LOG Entries 41–44). The PI
may not be able to chat with this agent again, so this file is written so that **a future agent, or a
non-expert user guided by one, can continue with no other context**.

**Reading order for a new agent:**
1. this file;
2. `docs/HANDOFF.md` (operations detail);
3. `docs/CONTEXT.md` (research context);
4. `RESEARCH_LOG.md` Entries 36–44 (latest history);
5. `docs/DECISIONS.md` (what was approved).

If documents disagree, the newest RESEARCH_LOG entry wins.

---

## 0. The five rules (from the PI; never break them)

1. **Benchmark / method fidelity.** Never swap the benchmarks (CALVIN, RLBench, ALFRED / AI2-THOR) or change the
   methodology (protocols, metrics, budgets, baselines, training data) without the PI's approval. Investigate, then
   propose with a recommendation. Bug fixes that restore the approved protocol are fine: log them, and mark them
   "IMPLEMENTED / PI to review" in DECISIONS.
2. **Breadth-first** (D10): the main comparison (hierarchical vs flat, seed 0) on every benchmark first; then seeds,
   ablations and extra baselines.
3. **Everything resumable** through ONE orchestrator. A stop, crash or new runtime must never lose finished work.
4. **Report faithfully.** Failures included; interim numbers labelled as interim; never tune on test sets
   (pre-register selection rules on validation data, as in Entries 42–43).
5. **Compute and money are finite.**
   - Colab Pro: 200 compute units (CU) in total, ≈ **48 used**, ≈ 150 left. An L4 costs ~1.62 CU/h, billed while the
     runtime exists, busy or idle.
   - The PI's Claude credits are nearly exhausted (~$9 on 2026-09-26): be concise and cheap.
   - Give a cost estimate before anything expensive.

Other PI preferences:
- Short multiple-choice questions for real decisions.
- "Update all the logs" = RESEARCH_LOG + README status + HANDOFF + CONTEXT + DECISIONS + folder READMEs, then sync.
- Edit documents IN PLACE ("save, not save as"): no v2 copies.
- No Claude API inside the project (D2).
- Don't over-ask about trivia.

---

## 1. What the project is (one paragraph)

The project executes the student proposal *"Enhancing Long-Horizon Reasoning and Planning in VLA Models via
Hierarchical Planner-Executor Architecture"* (`Copy of VLA_Hierarchial Proposal.pdf`).
- **Planner** (`hvla/models/planner.py`): Flan-T5-base plus a frozen DINOv2 visual prefix and a memory of completed
  sub-goals. It emits `[PLAN] s1 [PLAN] s2 … [END]` and is re-invoked whenever the executor's `done` head fires.
- **Executor:** a DINOv2 ViT-S/14 plus a frozen MiniLM text encoder, with benchmark-specific action heads. It sees ONE
  sub-goal at a time.
- **Flat baseline:** the same executor network given the full instruction.
- **RT-1:** a reimplemented direct baseline (CALVIN).
- **Benchmarks:**
  - CALVIN D→D and ABC→D (protocols P1 = official, P2 = compound instruction, the proposal's multi-step test);
  - RLBench PerAct-18 (PerAct's protocol, fork, and data);
  - ALFRED (AI2-THOR 2.1.0; valid_seen / valid_unseen);
  - later, a supplementary AI2-THOR 5.0 scripted suite.

---

## 2. Results so far (all seed 0)

### 2.1 CALVIN D→D (1000 official chains; average completed length out of 5; 95% CI)
| protocol | hierarchical | flat (same net) | RT-1 | executor-only |
|---|---|---|---|---|
| **P2** (multi-step) | **1.148** (1.068–1.228) | 0.125 | 0.101 | n/a |
| P1 (official) | 1.070 | 0.598 | 0.308 | **1.920** |

- P2 paired hierarchical − flat: +1.02, Wilcoxon p = 1.4e-91.
- **Why executor-only wins P1** (Entry 43): the executor's `done` head fires prematurely. That, followed by the planner
  answering `[END]`, is how **83.9%** of the P1 chains end (36.4% of P2; a further 55.4% of P2 chains fail on a sub-task
  after such an early `done`). The median early stop comes 41 steps into a sub-task. Fixing it is a method change
  (options in §5, Q2).
- Planner-only: all plan metrics 1.0. Caveat: P2 lists the sub-tasks in order, so the planner segments rather than
  reasons.

### 2.2 CALVIN ABC→D (1000 chains)
- Planner-only: all 1.0.
- **P2 hierarchical 0.789** (0.719–0.859) vs **flat 0.117** (0.096–0.139).
- P2 RT-1 and P1 ×4 (hierarchical, flat, RT-1, executor-raw) were running or queued at the stop.

### 2.3 RLBench PerAct-18 (18 tasks × 25 test episodes; mean success over tasks; protocol v2)
| recipe | flat | hierarchical | note |
|---|---|---|---|
| protocol v1 (buggy harness) | 0.011 | ~0.01 | INVALID, set aside |
| expert keyframe replay | 0.882 | n/a | harness ceiling (close_jar 0.00: not solvable by keyframe replay) |
| r1: no augmentation | 0.080 | 0.071 | overfits |
| r2: + shift augmentation + PerAct collision labels | 0.100 | 0.118 | |
| **r3: + patch-centre depth reference (current choice, val-selected)** | **0.096** | **0.131** | paired McNemar p = 0.037 (34 vs 18) |
| r4: + XYZ depth input + patch-conditioned rotation + workspace-bounded decoding | training at the stop | | decided on val (rule in §4.2) |

### 2.4 ALFRED
- The pipeline is reviewed, fixed and extended to both language settings (D19), and passed a Colab smoke test.
- It is **blocked by render speed** (§5, Q1).
- No results yet.

---

## 3. HOW TO RUN IT: a step-by-step guide for a non-expert user (with an agent helping)

### 3.1 What exists where
| thing | where | what it is |
|---|---|---|
| Laptop project | `D:\VLA-` | all code + docs; the laptop only edits code (no heavy compute; it once filled C: and crashed WSL) |
| Google Drive (on the laptop) | `G:\My Drive\VLA-project` | the persistent project root: code mirror `repo/`, `data/`, `runs/` (checkpoints), `results/`, `archive/` (datasets), `envs/` |
| Same folder, seen from Colab | `/content/drive/MyDrive/VLA-project` | |
| **The notebook** (the control panel) | Drive `VLA-project/repo/colab/VLA_colab.ipynb` = https://colab.research.google.com/drive/1UKLit6kgNr-MMUzNI8RLccVxG_C1oGmj | edited in Colab; the laptop copy `colab/VLA_colab.ipynb` is only a snapshot |
| **Bookmark URL** (connects the agent) | https://colab.research.google.com/drive/1UKLit6kgNr-MMUzNI8RLccVxG_C1oGmj#mcpProxyToken=0xjWma_WFOL0jjMn9me4Iw&mcpProxyPort=18765 | the same notebook plus the bridge token; also in `%USERPROFILE%\.colab_bridge\connect_url.txt` |
| Colab bridge | `D:\VLA-\colab_bridge` | small program on the laptop that lets any Claude session drive the notebook (see §3.4) |

### 3.2 Starting a work session (the PI does steps 1–4; an agent can do the rest)
1. **Laptop:** make sure Google Drive for desktop is running (G: drive visible) and the laptop will stay awake (plugged
   in, sleep disabled). Colab Pro has no background execution: the browser tab must stay open.
2. **Start the bridge** (only needed after a reboot; harmless otherwise). In PowerShell:
   `powershell -File D:\VLA-\colab_bridge\start_bridge.ps1`. It prints "colab bridge started" or "already running".
3. **Open the bookmark URL** (§3.1) in Chrome. If Colab asks to allow the MCP / local connection, click **Allow**.
   Close any other tabs of the same notebook.
4. **Choose the runtime:** menu *Runtime → Change runtime type → L4 GPU → Save*. Use L4 for training and evaluation;
   "CPU" only for downloads.
5. Run the cells **in this order**. Each has a tag on its first line and finishes within seconds unless noted.

   | cell | what it does | expected output |
   |---|---|---|
   | `[cell:mount]` | mounts Google Drive | a Google popup: **the PI must click through and allow**; then "Mounted at /content/drive" |
   | `[cell:setup_start]` | starts the ~10–25 min setup in the background | "setup started" |
   | `[cell:setup_status]` | shows setup progress (waits ≤90 s) | re-run until it says **"setup: DONE"** |
   | `[cell:orch_start]` | starts the job runner (orchestrator) in the background, with parallel slots gpu=2, cpu=2, prep=2 | "orchestrator started … pid [...]" |
   | `[cell:status]` | one-screen status: GPU, disk, setup, orchestrator, running jobs, last log lines | "orchestrator: alive", job counts |
   | `[cell:refresh_code]` | after code changes: pulls code from Drive and restarts the orchestrator (running jobs continue) | "code refreshed … orchestrator started" |
   | `[cell:orch_stop]` | stops only the orchestrator (jobs keep running) | |
   | `[cell:scratch]` | free cell for the agent | |

6. That's it. Everything resumes automatically:
   - finished jobs are skipped;
   - training resumes from `ckpt_last.pt`;
   - evaluations skip finished chains and episodes.

### 3.3 Stopping, limits, money
- **To stop and stop paying:** *Runtime → Disconnect and delete runtime*. Nothing is lost beyond the few minutes in
  flight.
- A Colab Pro runtime lives **at most ~24 h**; then repeat §3.2 steps 3–5.
- The `status` cell (run by the bridge every 20 min as the keep-alive) **automatically releases the runtime** when the
  orchestrator has exited, i.e. when the queue is finished.
- **Never:**
  - press F5 on an UNSAVED notebook (it once wiped one);
  - run `du`/`find` over Drive in a cell (it blocks the kernel for 30+ min);
  - close the tab or let the laptop sleep during a run;
  - judge whether a job is hung from the laptop's G: view (it lags by minutes to hours; ask Colab instead).

### 3.4 How an agent (Claude Code) controls Colab
- **MCP server `colab`** (registered at user scope; `http://127.0.0.1:18766/mcp`) = the bridge.
  - Tools: `colab_status`, `colab_connect`, `colab_run(code, cell_tag='scratch')`, and
    `colab_call(tool, arguments)`. The raw tools behind `colab_call` are get_cells, add_code_cell, add_text_cell,
    update_cell, run_code_cell, delete_cell, move_cell. There is **no interrupt**: only the user can press
    *Runtime → Interrupt execution*.
  - Each call must finish in <110 s. Start long work with `setsid nohup … &` and poll.
- **Fallback without MCP:**
  `D:\VLA-\colab_bridge\.venv\Scripts\python.exe D:\VLA-\colab_bridge\cli.py status | connect | run <file.py|-> [cell_tag] | call <tool> '<json>'`.
- **First call in a new session:** `colab_status`.
  - If `connected: false`: run `start_bridge.ps1`, then `colab_connect` (it opens the bookmark), and ask the user to
    close older tabs.
  - After a bridge restart or laptop reboot, the tab does NOT reconnect by itself.
- **Bridge files:**
  - `%USERPROFILE%\.colab_bridge\`: `token.txt`, `bridge.log`, `bridge.out`, `last_status.txt` (the last keep-alive
    output), `connect_url.txt`;
  - `colab_bridge\config.json`: `notebook_url`.
- **Bridge auto-start at logon is NOT set up** (the agent was not allowed to). The PI can run this once in PowerShell:
  `$s=(New-Object -ComObject WScript.Shell).CreateShortcut("$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\colab_bridge.lnk"); $s.TargetPath="powershell.exe"; $s.Arguments='-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "D:\VLA-\colab_bridge\start_bridge.ps1"'; $s.Save()`
- **Changing code:**
  1. edit on the laptop;
  2. `powershell -File D:\VLA-\scripts\sync_code_to_drive.ps1` (mirrors hvla, scripts, colab and docs; it skips
     `*.ipynb`);
  3. wait until the change is visible on Drive (check from a cell);
  4. run the `refresh_code` cell, or `nb.refresh_code(reset=[...])`.
  - The orchestrator re-reads `jobs.py` every 30 s; `run.py` changes need the restart.
- **Permission-classifier blocks happen:**
  - blocked: the Startup-folder shortcut, and downloading and running NVIDIA's installer;
  - after a block, even harmless Colab commands in that line of work were blocked.
  - Don't work around a block; ask the user to approve or to add a permission rule.

### 3.5 Orchestrator cheat-sheet (`hvla/orchestrate/run.py`, registry `hvla/orchestrate/jobs.py`)
- **State:** `runs/orchestrator/state_gpu-cpu-prep-net.json`. It is replaced whole every 30 s and is reliable on G: when
  Drive syncs. Also `orchestrator.log` and `logs/<job>.log`.
- **Slots:** one job per slot; `--slots gpu=2,cpu=2,prep=2` gives 2 per resource.
  - `gpu` = training; `cpu` = CALVIN/ALFRED evals; `prep` = data prep + RLBench evals; `net` = downloads.
  - Registry order = priority.
- **`hold.txt`:** job-name prefixes NOT to start. Now: `download_calvin_full` (D17) and the ALFRED prefixes
  `render_alfred`, `build_alfred`, `alfred_`, `train_alfred`, `eval_alfred`.
- **`reset.txt`:** prefixes whose attempt counters are cleared (consumed on read). It also re-queues DONE jobs whose
  final artefact is no longer valid.
- Max 3 attempts per job, then "failed"; its dependants become "blocked".
- **Stall watchdog:** a job whose progress files are unchanged for 30 min (45 for RLBench/ALFRED evals) is killed and
  retried.
- **Adoption on restart:** running jobs are re-adopted by host + pid, using the current registry resource; an adopted
  job with no free slot becomes "overflow" and is watched until it exits.
- **Quick status cell:**
  ```python
  import json; st=json.load(open('/content/drive/MyDrive/VLA-project/runs/orchestrator/state_gpu-cpu-prep-net.json'))
  print({k:v['status'] for k,v in st.items() if v['status']!='done'})
  ```

---

## 4. State at the stop (2026-09-26 ~16:00 UTC; the PI is disconnecting the runtime)

### 4.1 Jobs
- **Running when stopped (all resume automatically):**
  - `train_rlbench_executor_r4_s0` and `train_rlbench_flat_r4_s0` (in parallel; ~step 6–7k of 20k; checkpoint every
    1000 steps);
  - `eval_ABC_P2_rt1_s0` and `eval_ABC_P1_hierarchical_s0` (partial chains are kept).
- **Queued (automatic):**
  - `eval_rlbench_flat_r4_s0`, `eval_rlbench_hierarchical_r4_s0` (after r4 training);
  - `eval_ABC_P1_flat_s0`, `eval_ABC_P1_rt1_s0`, `eval_ABC_P1_executor_raw_s0`.
- **Held:** ALFRED (17 jobs, reviewed version); full CALVIN zips (D17).
- **Timing on a fresh runtime (setup ~15 min):**
  - r4 training ≈ 1.2 h more (both in parallel);
  - r4 evals ≈ 40–60 min (both in parallel);
  - each CALVIN eval ≈ 2.5–3.5 h (2 in parallel);
  - the remaining CALVIN work ≈ 6–8 h wall time.
  - **Estimated cost to finish the queued stage-1 work (excluding ALFRED): ≈ 9–10 h of L4 ≈ 15–16 CU.**

### 4.2 The r3-vs-r4 decision (pre-registered in Entry 43; do it BEFORE looking at the r4 test results)
- When both r4 trainings are done, run in a cell (background, ~5 min):
  `cd /content/drive/MyDrive/VLA-project && bash /content/repo/colab/env.sh rlbench -m hvla.tools.diag_rlbench --part offline --skip-labels --models executor_r4,flat_r4`
- Then compute each model's held-out-VAL rate of >30 cm errors from
  `results/rlbench/diagnostics/offline_rows_{executor_r4,flat_r4}_val.npy` (same code as Entry 42/43: `err_m > 0.3`).
- **Rule:** r4 replaces r3 as the main RLBench recipe only if the mean of the two val rates is below **0.0645**
  (r3's); tie → the lower median error. Log the decision, then the test results (all recipes stay reported).
- Reference val numbers:

  | | >30 cm | median error |
  |---|---|---|
  | executor r3 | 0.057 | 2.65 cm |
  | flat r3 | 0.072 | 2.71 cm |
  | executor r2 | 0.075 | |
  | flat r2 | 0.069 | |

---

## 5. OPEN QUESTIONS FOR THE PI (ask as short multiple-choice; recommended option first)

**Q1. ALFRED rendering (BLOCKER for stage 1).**
- Situation: THOR 2.1.0 renders in software on Colab (~3.7 s/frame measured under full CPU load; the machine has
  NVIDIA driver 580.82.07 but no NVIDIA GLX libraries). The train split (~6,574 trajectories × ~50 frames) would take
  days.
- Recommended fix: download NVIDIA's official `NVIDIA-Linux-x86_64-580.82.07.run` (396 MB, download.nvidia.com);
  extract only (`--extract-only`, no install, system CUDA untouched) into /content; start a GPU-backed Xorg on `:1`
  with `nvidia_drv.so` + `libglxserver_nvidia.so` from the extract (`ModulePath`, virtual screen, BusID PCI:0:3:0,
  `UseDisplayDevice None`); run THOR with `DISPLAY=:1` and `__GLX_VENDOR_LIBRARY_NAME=nvidia`; then measure s/frame.
  Needs `apt-get install xserver-xorg-core mesa-utils`.
  - **The agent's permission classifier blocked this** ("code from external"). The PI must approve it explicitly,
    or add a permission rule.
- Alternatives (methodology changes): train on a subset of ALFRED train trajectories; or convert ALFRED's
  pre-rendered `full_2.1.0` (116 GB, millions of files) per trajectory on the local SSD.
- Also: measure uncontended CPU render speed (with no other jobs running) before deciding.

**Q2. CALVIN `done` head (biggest lever on the main result).** Premature `done` ends 84% of P1 hierarchical chains.
Options (method changes):
- (a) recalibrate / retrain the done head (e.g. positive labels only on true completion frames, class weights),
  validated on held-out windows;
- (b) a done threshold / N consecutive positives, tuned on validation chains;
- (c) confirm `done` with the planner's visual check;
- (d) ignore `done` for the first k steps.

Recommended: (a) or (b), with a validation sweep, applied identically wherever the done head is used (CALVIN and
ALFRED).

**Q3.** Harder CALVIN planner tests (goal-only instructions, the −vision ablation), since P2 lets the planner merely
segment. Offered, not decided.

**Q4. RLBench budget.** 20k steps × 32 was never formally approved; the PI said no significantly longer training.
Also confirm the RLBench r2/r3/r4 recipe changes (D22–D24 + Entry 43), and how to frame RLBench: 2D executor vs
PerAct's 2D Image-BC baselines at ~0–2%; ceiling 0.88.

**Q5. RT-1 fairness:** val loss flat after 2k steps (loss is library-scaled); 27k / 40k-step budgets follow the
same-frames rule. Report with a caveat, or retune (needs approval)?

**Q6. Stage-2 scope and cost** (see §6): seeds 1–2 at 200 chains (A7 fallback), ablations, SmolVLA / CLIP-RT proxies
(B3: the CLIP-RT action mapping is still open, pending a memory probe), CALVIN→RLBench transfer (D3), RLBench
multi-step subset (A4b), AI2-THOR 5.0 suite.

**Q7.** Full CALVIN splits (D15/D17): download only on training-free days (Drive ~750 GB/24 h upload quota). Using
unlabelled play data in training needs a separate approval.

**Q8.** Bridge auto-start at logon: the PI can run the one-liner in §3.4.

---

## 6. THE PLAN (in order; each item names its cost and whether it needs the PI)

### Stage 1: main comparison, seed 0 (in progress)
1. **Resume the runtime** (§3.2). Automatic: finish r4 training → the r4 evals; the remaining CALVIN ABC evals
   (P2 RT-1, P1 ×4). ≈ 15 CU.
2. **r3-vs-r4 decision** on val (§4.2) → log it and update README/CONTEXT/HANDOFF/DECISIONS (a D25 row for r4:
   IMPLEMENTED / PI to review).
3. **ALFRED:**
   - get the PI's answer to Q1;
   - if GPU X works: measure render s/frame on 10 trajectories, estimate total CU, tell the PI;
   - then remove the ALFRED lines from `runs/orchestrator/hold.txt`;
   - the jobs run: render (prep) → store → executor + flat_g/flat_s + planners (gpu, 2 in parallel) → 8 evals
     (cpu, 2 in parallel);
   - estimates (`docs/ALFRED_REVIEW.md` §5): training ~6–7 GPU-h in total; evals ~8–12 h with cpu=2.
   - First inspect the eval smoke output (`/content/alfred_eval_smoke*`, lost with the runtime: re-run per
     ALFRED_REVIEW §5 step 5 with `--limit 2`).
4. **Stage-1 report:** tables per benchmark (hierarchical vs flat vs RT-1 where it applies), paired tests, CIs, the
   `done` analysis, the RLBench harness story (v1 invalid → v2), and all recipes.

### Stage 2 (after stage 1; needs PI scope + cost approval)
- Seeds 1–2 for the main model + direct baselines (A7 fallback: 200 chains, labelled partial).
- Ablations A2 (1 seed, 200 chains): planner-only, executor-only (done), −memory, −vision, −PLAN tokens, single-module
  + PLAN tokens.
- The Q2 `done` fix, if approved, then re-evaluation.
- Proxies: SmolVLA, CLIP-RT (memory probe first; B3).
- References (cite-only numbers).
- CALVIN→RLBench zero-shot transfer (D3).
- RLBench multi-step subset (A4b; demos generated with PerAct's fork, A5).
- AI2-THOR 5.0 scripted suite (D6, supplementary; report separately).

### Stage 3: write-up
- The paper tables and figures from `results/`.
- A limitations section: the P2 segmentation caveat, the RLBench 2D executor, the RT-1 caveat, single seed.

---

## 7. PROBLEMS, RISKS, CONSTRAINTS (read before acting)

- **Money / CU:** ~150 CU left. L4 = 1.62 CU/h even when idle, so disconnect when the queue is empty (the status cell
  auto-releases when the orchestrator exits). The PI's Claude credits are nearly gone: prefer long-running automatic
  jobs over chatty polling.
- **24 h runtime limit;** laptop must stay awake with the tab open.
- **Drive:**
  - a single file reads at ~10 MB/s on the FUSE mount (parallel readers ~170 MB/s); millions of small files are
    impossible (hence the PerAct zips + local SSD);
  - an upload quota of ~750 GB/day;
  - Drive for desktop can stall 10+ min even for `state_*.json`: check via the bridge instead.
- **The renderer matters:**
  - CALVIN evals are on L4 NVIDIA EGL (a different GPU may render differently);
  - RLBench must use `RenderMode.OPENGL` (PerAct's);
  - ALFRED is currently software-rendered (Q1).
- **RLBench fork traps (Entry 42):**
  - never call `get_task_descriptions()` after `reset_to_demo`: it re-runs `init_episode`;
  - PerAct labels `ignore_collisions` from keyframe−1;
  - evaluation is stochastic (OMPL).
- **The CALVIN planner test is easy by construction** (P2 lists the steps); **ALFRED (s) likewise.** Report the (g)
  and (s) settings separately (D19).
- **Colab quirks:**
  - Colab's torch add-ons must be uninstalled after pinning torch (setup does this);
  - Secrets are only readable in the kernel (HF_TOKEN is passed by `orch_start`);
  - a notebook Interrupt kills processes started from the notebook (everything is `setsid` now);
  - Xvfb is restarted by `ensure_display.sh`.
- **Library pins:**
  - training: py3.13, torch 2.14.0+cu126, torchvision 0.29.0, transformers 5.17.0;
  - simulator envs: py3.8; env cache key f004372a (editing `colab/build_env.sh` forces a ~15 min rebuild).
- **Third-party commits:** calvin fa03f01, PyRep 8f420be, RLBench_peract ad99195, alfred f91f4c0,
  pytorch_robotics_transformer 9c7057a, CoppeliaSim 4.1.0.
- **The laptop must not run heavy jobs** (two incidents on day 1).

---

## 8. Where everything is (Drive `VLA-project/`)
| path | content |
|---|---|
| `runs/calvin/<model>_{D,ABC}_s0/` | CALVIN checkpoints: executor, planner_full, flat, rt1 |
| `runs/rlbench/{executor,flat}_{s0,r2_s0,r3_s0,r4_s0}/`, `planner_s0/` | RLBench checkpoints per recipe (r1 = `_s0`) |
| `results/calvin/{D,ABC}/<P1|P2>_<model>_s0/` | `summary.json` + `chains.w*.jsonl` (with `planner_calls` for the `done` analysis) |
| `results/rlbench/{flat,hierarchical}_{s0,r2_s0,r3_s0,r4_s0}/`, `expert_replay/` | `summary.json` (protocol 2) + `episodes.w*.jsonl` |
| `results/rlbench/_set_aside_2026-09-26_protocol_v1/` | invalid v1 results (README inside) |
| `results/rlbench/diagnostics/` | `report.json`, `offline.json`, `offline_rows_*.npy`, sim/replay jsonl, `workspace_bounds.json` |
| `data/rlbench/store/train/` | RLBench training store (+ `coll_kfm1.npy`, PerAct collision labels) |
| `archive/` | CALVIN shards, PerAct zips, ALFRED json, CoppeliaSim tarball |
| `runs/orchestrator/` | state, logs, `hold.txt`, `reset.txt` |

Laptop docs:
- `RESEARCH_LOG.md` (append-only, Entries 0–44);
- `docs/DECISIONS.md` (D0–D24, A1–A7, B1–B7);
- `docs/HANDOFF.md`, `docs/CONTEXT.md`;
- `docs/ALFRED_REVIEW.md` (the ALFRED review, job plan, smoke-test commands);
- `docs/EXPERIMENT_PLAN.md`, `docs/BASELINE_INVESTIGATION.md`;
- `colab_bridge/README.md`, `colab/README.md`.

Key code:
- `hvla/eval/rlbench_eval.py` (protocol v2, expert agent, r4 decoding);
- `hvla/models/rlbench_executor.py` (r3/r4 options);
- `hvla/train/train_rlbench_executor.py` (`--shift-pad`, `--coll-label`, `--depth-ref`, `--r4`);
- `hvla/tools/diag_rlbench.py`;
- `hvla/rlbench/coll_labels.py`;
- `colab/nb.py` (the notebook's functions);
- `hvla/alfred/*` + `hvla/eval/alfred_eval.py` (`--lang g|s`, `--limit`).

## 9. What happened on day 2 (2026-09-26), in brief
1. The **Colab bridge** was built: Colab control is now independent of Claude sessions; the notebook was ported in
   place to tagged cells; the orchestrator runs in the background.
2. **RLBench:**
   - v1 results traced to 2 harness bugs (wrong renderer; a second `init_episode`) → protocol v2 + an expert-replay
     ceiling;
   - recipes r2 (augmentation + PerAct labels) and r3 (depth reference), both val-selected;
   - r4 (3D input, conditioned heads, bounded decoding) started.
3. **Orchestrator:** fixed the adoption slot bug; parallel slots; re-queue via reset.txt.
4. **CALVIN:** ABC→D P2 done (0.789 vs 0.117); `done`-head failure mode quantified.
5. **ALFRED:** D19/D20 decided; pipeline reviewed and fixed; smoke test passed; render-speed blocker.

## 10. First 30 minutes for the next agent
1. Read this file.
2. `colab_status`. If not connected, guide the user through §3.2 (bridge, bookmark, L4, cells).
3. Run the `status` cell and confirm the orchestrator is alive and the r4 trainings are resuming.
4. Ask the PI **Q1** (ALFRED rendering permission) and **Q2** (the `done` fix) as multiple choice.
5. When r4 training is done: the §4.2 decision, then log it and update the docs in place, and sync.
6. Keep replies short; the PI is cost-constrained.
