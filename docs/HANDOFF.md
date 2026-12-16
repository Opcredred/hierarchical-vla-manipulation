# HANDOFF: everything a new agent needs to continue this project

Written 2026-09-25 (end of day 2) so another agent can take over with no loss of context; updated through Entry 42 (2026-09-26 18:45 IST).
**Start with `docs/FUTURE_PLAN.md` (the complete takeover guide, Entry 44).** Then this file, `RESEARCH_LOG.md` Entries 36–44, and `docs/DECISIONS.md`.
**Rule 0:** the PI (the user) approves every methodology choice. Do not change benchmarks, protocols, metrics,
budgets or baselines without asking. Investigate, then propose (see "Working rules" below).

---

## 1. What the project is

Executing the research proposal *"Enhancing Long-Horizon Reasoning and Planning in VLA Models via Hierarchical
Planner-Executor Architecture"* (`Copy of VLA_Hierarchial Proposal.pdf`).

- **Method:**
  - **Planner:** Flan-T5-base with a frozen DINOv2 visual prefix and a memory of completed sub-goals. It emits
    `[PLAN] s1 [PLAN] s2 … [END]` and is re-invoked closed-loop whenever the executor's `done` head fires.
  - **Executor:** DINOv2 ViT-S/14 plus frozen MiniLM text, sees ONE sub-goal at a time.
  - **Flat baseline:** the same executor network given the full instruction.
  - **Also:** RT-1 (reimplemented), plus later proxies.
- **Benchmarks (proposal's own; D0 rejected a custom simulator):**
  - CALVIN D→D and ABC→D;
  - RLBench PerAct-18;
  - ALFRED (AI2-THOR 2.1.0), plus a supplementary AI2-THOR 5.0 scripted suite.
- Full design: `docs/EXPERIMENT_PLAN.md`. Baselines: `docs/BASELINE_INVESTIGATION.md` §10.
  Decisions D0–D18, A1–A7, B1–B7: `docs/DECISIONS.md`.

## 2. Where things run NOW (since 2026-09-25, decisions D12–D18)

- **All compute runs on Google Colab Pro** (200 compute units; L4 GPU runtime reported by the PI at **1.62 CU/h**;
  CPU runtime is much cheaper). Storage: **Google Drive 5 TB**.
- **The laptop** (Windows 11, RTX 4050 6 GB, 16 GB RAM, `D:\VLA-`) only edits code and syncs it to Drive. It must
  NOT run heavy jobs: two incidents (Entries 23, 24) — C: disk full and WSL OOM.
- **Google Drive for desktop** mounts Drive on the laptop at `G:\My Drive`. Project root on Drive:
  `G:\My Drive\VLA-project` = Colab `/content/drive/MyDrive/VLA-project`. Writes to G: are staged in a C: cache,
  so never write big data from the laptop; big data is created on Colab.
- **Driving Colab from Claude Code (since Entry 41): the persistent `colab_bridge`** (`D:\VLA-\colab_bridge`,
  README there). It is ONE daemon that runs independently of Claude, registered at user scope as MCP server `colab`
  (`http://127.0.0.1:18766/mcp`). Every Claude session and subagent shares it, and starting or ending a session
  never touches the Colab tab. The old per-session `colab-mcp` was removed; do NOT re-add it.
  - Start with `mcp__colab__colab_status`. If `connected` is false:
    1. make sure the bridge runs: `powershell -File D:\VLA-\colab_bridge\start_bridge.ps1` (idempotent);
    2. call `mcp__colab__colab_connect`: it opens the saved notebook with the fixed token (one tab per 2 min at
       most) and waits 60 s;
    3. ask the PI to close older duplicate tabs of the same notebook.
    Colab does not reconnect by itself after a bridge restart or laptop reboot; one `colab_connect` is needed then.
  - `mcp__colab__colab_run(code, cell_tag='scratch')` puts code in a tagged cell, runs it and returns its output.
    `colab_run(code='', cell_tag='status')` runs a project cell as is. `colab_call(tool, arguments)` gives the raw
    tools: get_cells / add_code_cell / add_text_cell / update_cell / run_code_cell / delete_cell / move_cell.
  - Fallback without MCP tools: `D:\VLA-\colab_bridge\.venv\Scripts\python.exe D:\VLA-\colab_bridge\cli.py
    status|connect|run <file|->|call <tool> '<json>'`.
  - Keep every call under ~110 s. Long work runs in the background (setsid nohup) and is polled.
  - There is no interrupt tool: a stuck cell needs the PI (Runtime → Interrupt execution).
  - The PI must switch the runtime type (CPU ↔ L4) and click the Drive auth popup (once per runtime).
  - The bridge runs the `[cell:status]` cell every 20 min as the keep-alive. It auto-releases the runtime once the
    orchestrator has exited (2 ticks). Last output: `%USERPROFILE%\.colab_bridge\last_status.txt`.

### 2.0 The notebook (ported in Entry 41)
- **Live notebook:** `VLA-project/repo/colab/VLA_colab.ipynb` =
  `https://colab.research.google.com/drive/1UKLit6kgNr-MMUzNI8RLccVxG_C1oGmj`. It is edited through the bridge
  and Colab saves it. The code mirror skips `*.ipynb`; the laptop copy `colab/VLA_colab.ipynb` is only a snapshot.
- **Cells** (tag on line 1, `# [cell:<name>]`):
  - `mount`, `setup_start`, `setup_status`, `orch_start`, `status`, `refresh_code`, `orch_stop`, `scratch`;
  - each is one line calling `repo/colab/nb.py`, and all return within seconds;
  - setup and the orchestrator run in the background (own sessions), so the kernel is always free.
- **Fresh runtime:** mount (PI clicks auth) → setup_start → setup_status until DONE → orch_start → status.
- **New code:** run `scripts/sync_code_to_drive.ps1`, then the `refresh_code` cell (rsync + restart the
  orchestrator; running jobs are re-adopted).
- **History (Entry 36):** the old colab-mcp reload once wiped an UNSAVED notebook. Never keep anything in unsaved
  notebooks; reloading the SAVED notebook is safe (the runtime and jobs keep going).
- **Monitoring without Colab:** `G:\My Drive\VLA-project
uns\orchestrator\state_gpu-cpu-prep-net.json` (replaced
  whole, reliable). Appended logs on G: lag by hours.

### 2.1 Colab session layout (per session; lost when the runtime ends)
| path | what |
|---|---|
| `/content/drive/MyDrive/VLA-project` | persistent project root (`HVLA_PROJECT`) |
| `/content/repo` | copy of the code (from Drive `repo/`); the orchestrator imports from here |
| `/content/fast` | local SSD hot data (`HVLA_FAST`): CALVIN shards, RLBench store, unpacked PerAct test split |
| `/content/third_party` | calvin, PyRep, RLBench_peract, alfred, pytorch_robotics_transformer, CoppeliaSim 4.1 |
| `/root/mamba/envs/{calvin,rlbench,alfred}` | py3.8 simulator envs (restored from Drive `envs/*.tar.zst`) |
| `/content/hf_cache` | pretrained weights (dinov2-small, all-MiniLM-L6-v2, flan-t5-base) |
| `/content/orch_gpu.out` | stdout of the running orchestrator |
| `/content/setup.out` | stdout of `colab/setup.sh` |
| Xvfb `:99` | virtual display for CoppeliaSim / AI2-THOR |

### 2.2 Drive layout (`VLA-project/`)
| path | what |
|---|---|
| `repo/` | code mirror; update with `scripts/sync_code_to_drive.ps1` on the laptop (robocopy /MIR of hvla, scripts, colab, docs + README + log) |
| `archive/calvin/task_D_D`, `task_ABC_D` | CALVIN language-window shards (3,135 and 9,266 files), fetched on Colab |
| `archive/rlbench/peract_zips/{train,test}/<task>.zip` | PerAct-18 zips (74 + 19 GB), CRC-checked; kept zipped (~3.6 M files would not fit Drive) |
| `archive/alfred/json_2.1.0` | ALFRED trajectories (6,574 / 251 / 255) |
| `archive/installers/` | CoppeliaSim tarball |
| `envs/{calvin,rlbench,alfred}-f004372a.tar.zst` | cached simulator envs; the key = md5 prefix of `colab/build_env.sh` (changing that file forces a rebuild unless you re-key, see Entry 27) |
| `data/calvin/` | fetch_state (meta, `*.complete` flags, member tables), labels, planner chains + features, USE embeddings, official eval chains |
| `data/rlbench/` | keyframe_dataset/{train,test} (pkl.gz + manifest.json), store/train (memmap backup), planner/ (after its job runs), fetch_state flags |
| `runs/calvin/<model>/` | checkpoints + metrics.jsonl + train.log |
| `runs/orchestrator/` | `state_<resources>.json`, `orchestrator.log`, `logs/<job>.log`, `hold.txt`, `reset.txt` |
| `runs/colab_logs/` | setup logs per session |
| `results/calvin/<split>/<protocol>_<model>_s<seed>/` | chains.w*.jsonl + summary.json |
| `results/calvin/_set_aside_2026-09-25/` | partial evals NOT reported (laptop D3D12 renderer; mixed-renderer planner_only); see README.txt there |
| `results/rlbench/…` | RLBench evals (not started yet) |

## 3. How to (re)start a Colab session: exact procedure

**Since Entry 41, do this through the notebook's tagged cells via the bridge (§2, §2.0): mount → setup_start → setup_status → orch_start → status.** The raw steps below are what those cells do (`colab/nb.py`), and a fallback.

1. PI: open a notebook in Colab, choose the runtime (L4 GPU for training/eval; CPU for downloads only).
2. Agent: `open_colab_browser_connection`, then run a cell that mounts Drive (the PI clicks auth):
   `from google.colab import drive; drive.mount('/content/drive')`.
3. Run setup in the background (≈10 min with the env caches; ≈18 min on first build), and poll `/content/setup.out`
   until `SETUP DONE`:
   `subprocess.Popen('nohup bash /content/drive/MyDrive/VLA-project/repo/colab/setup.sh calvin rlbench alfred > /content/setup.out 2>&1 &', shell=True)`.
   `setup.sh` does 9 steps:
   1. code copy;
   2. apt;
   3. pin torch 2.14.0+cu126 / torchvision 0.29.0 / transformers 5.17.0 and uninstall Colab's torchaudio,
      torchcodec, torchao, torchtune, torchdata;
   4. third-party repos at pinned commits;
   5. CoppeliaSim plus the three PyRep-install fixes: `libcoppeliaSim.so.1` link, PyRep's `simAddOnScript_PyRep.lua`,
      `allowOldEduRelease=7501`;
   6. envs from the Drive cache;
   7. HF weights;
   8. NVIDIA EGL registration (`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`) + Xvfb :99;
   9. stage CALVIN shards to local SSD (parallel, size-verified).
4. Start the orchestrator in the background, **passing the HF token** (Colab Secrets are readable only in the
   kernel, not by background processes):
   ```python
   import os, subprocess
   from google.colab import userdata
   os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
   subprocess.Popen('source /content/repo/colab/vars.sh && cd $HVLA_PROJECT && nohup python3 -m hvla.orchestrate.run '
                    '--resources gpu,cpu,prep,net --exit-when-idle > /content/orch_gpu.out 2>&1 &',
                    shell=True, executable='/bin/bash', env=os.environ.copy())
   ```
   On a CPU runtime use `--resources net` (downloads only).
5. Every job is resumable. After a disconnect, just redo steps 2–4: finished jobs are skipped, training resumes
   from `ckpt_last.pt`, evals skip finished chains/episodes.
6. After editing code on the laptop:
   - run `powershell -File D:\VLA-\scripts\sync_code_to_drive.ps1`;
   - wait until the change is visible on Drive (Drive for desktop uploads with a delay; check file content from a
     cell);
   - in Colab, `rsync -a --delete --exclude __pycache__ /content/drive/MyDrive/VLA-project/repo/ /content/repo/`.
   The orchestrator re-reads `jobs.py` every 30 s cycle; running jobs keep their old code.

### 3.1 Orchestrator (`hvla/orchestrate/run.py`, registry `hvla/orchestrate/jobs.py`)
- **Slots:** one job per resource: `gpu` (training; also staging jobs), `cpu` (simulator evaluation), `prep`
  (data preparation; own slot on Colab), `net` (downloads). Registry order = priority (breadth-first, D10).
- **`done()`:** a job is done when its final artefact exists (e.g. `ckpt_40000.pt`, `summary.json` with
  `complete`, `.complete` flags). Dependencies are file-based.
- **Retries:** max 3 attempts, then `failed`; dependants become `blocked`.
- **`runs/orchestrator/hold.txt`:** job-name prefixes NOT to start. Current content: `download_calvin_full` (D17).
- **`runs/orchestrator/reset.txt`:** job-name prefixes whose attempt counters are cleared. It is consumed on read
  and **only affects jobs that are not running**. Since Entry 42 it also re-queues a DONE job, but only if that
  job's final artefact is no longer valid (e.g. results set aside after a harness fix).
- Hostname-checked adoption of running jobs; disk guard (Colab: `/content` ≥ 15 GB free).
- **Adoption uses the job's CURRENT registry resource** (Entry 42 fix). A second adopted job for an already-held slot
  is tracked as overflow until it exits, and never started that way.
- Restart the orchestrator safely with the notebook's `refresh_code` cell (or `nb.orch_stop()` / `nb.orch_start()`):
  running jobs keep going and are re-adopted.
- To restart a running job with new code: kill its process group (`os.killpg(os.getpgid(pid), 9)`); the pid is in
  `state_*.json`. It is relaunched next cycle (the kill counts as an attempt; reset it afterwards).
- **pkill trap:** `pkill -f <pattern>` inside a `bash -c "..."` that contains the pattern kills its own shell.
  Kill by PID.

### 3.2 Laptop tooling that still matters
- `scripts/sync_code_to_drive.ps1`: code → Drive.
- `scripts/upload_artifacts_to_drive.ps1`: one-off; already done.
- `scripts/run_all.ps1` / `stop_all.ps1` / `status.ps1`: laptop orchestrator. **Do not use** now; everything is on
  Colab.
- The laptop's WSL envs (`calvin`, `rlbench_peract`, `alfred`, `thor`) still work for small local debugging.
- Paths auto-resolve via `hvla/paths.py` (windows / wsl / colab).

## 4. State at handoff (updated 2026-09-25 19:02 UTC; L4 runtime up since ~09:07 UTC)

### 4.1 Finished
| item | result / artefact |
|---|---|
| All downloads | Entry 29 table (CALVIN both splits, PerAct-18 zips, ALFRED json) |
| CALVIN D→D executor s0 | `runs/calvin/executor_D_s0/ckpt_40000.pt` (trained on the laptop) |
| CALVIN D→D planner s0 | `runs/calvin/planner_full_D_s0/ckpt_last.pt` (laptop; val plan_exact 1.0) |
| CALVIN D→D flat s0 | `runs/calvin/flat_D_s0/ckpt_40000.pt` (laptop 0→12k, L4 12k→40k) |
| CALVIN D→D RT-1 s0 | `runs/calvin/rt1_D_s0/ckpt_27000.pt` (L4, 3.5 h; val loss flat) |
| CALVIN ABC→D executor s0 | `runs/calvin/executor_ABC_s0/ckpt_60000.pt` (L4, 3.15 h) |
| Planner-only D→D | all plan metrics 1.0 on 1000 chains (see §5 caveat) |
| **P2 hierarchical D→D** | **avg len 1.148** (CI 1.068–1.228), SR@1..5 .623/.274/.142/.076/.033 |
| **P2 flat D→D** | **avg len 0.125** (CI 0.104–0.147), SR@1..5 .119/.006/0/0/0 |
| Paired hier − flat | +1.023 (CI 0.941–1.105), Wilcoxon p = 1.4e-91 (Entry 33) |
| RLBench keyframe datasets | test 448 eps (2 skipped), train 1,787 eps (13 skipped), 42,627 transitions |
| RLBench store (train) | built + Drive backup |
| RLBench harness | flat + hierarchical + parallel driver smoke-tested (Entry 31) |

### 4.2 Running at handoff (19:02 UTC)
- `eval_D_P2_rt1_s0` (cpu slot): **849/1000 chains, interim avg len 0.097** (SR@1 ≈0.088). ~50 s/chain/worker,
  4 workers, ~30 min left. The final summary will be `results/calvin/D/P2_rt1_s0/summary.json`.
- `train_planner_full_ABC_s0` (gpu slot): step ~3,900 at 1.65 it/s, train loss ~6e-5 (as for D→D).
- **Finished since the first handoff version:** `train_executor_ABC_s0` (60k steps, 3.15 h,
  `runs/calvin/executor_ABC_s0/ckpt_60000.pt`).

### 4.3 Queue (registry order; the orchestrator runs these automatically)
- **gpu:**
  - CALVIN ABC→D: (planner_full_ABC running), flat_ABC, rt1_ABC;
  - then RLBench (store already staged in this session): rlbench_planner_data, train_rlbench_executor_s0,
    train_rlbench_flat_s0, train_rlbench_planner_s0.
- **cpu:**
  - CALVIN D: P1_hierarchical, P1_flat, P1_rt1, P1_executor_raw;
  - CALVIN ABC: planner_only, P2 ×3, P1 ×4 (as their models finish);
  - RLBench: eval_rlbench_flat_s0, eval_rlbench_hierarchical_s0.
- **prep:** nothing left.
- **net:** only `download_calvin_full_*`, on hold (D17).
- **Not yet in the registry (next work, in D10 order):**
  1. **ALFRED main comparison**: renderer (`hvla/alfred/render.py`) validated on 1 trajectory (goal satisfied,
     0 failed actions); planner/executor data, training and official-metric eval still to be written.
     Its approach (A6) is approved.
  2. Stage 2+: seeds 1–2 at 200 chains (A7 fallback, D10), ablations (A2: −memory, −vision, −PLAN tokens,
     single-module + PLAN tokens), proxies (SmolVLA, CLIP-RT after a memory probe), references, the CALVIN→RLBench
     transfer test (D3), the RLBench multi-step subset (A4b; demos to be generated locally, A5).

### 4.3b Full job table at handoff (from `runs/orchestrator/state_gpu-cpu-prep-net.json`, registry order)
| job | status | attempts |
|---|---|---|
| `fetch_calvin_D` | done | 0 |
| `fetch_calvin_ABC` | done | 0 |
| `download_peract_rlbench18` | done | 0 |
| `download_alfred_json` | done | 0 |
| `prep_rlbench_test` | done | 0 |
| `prep_rlbench_train` | done | 0 |
| `stage_calvin_D` | done | 0 |
| `train_executor_D_s0` | done | 0 |
| `train_planner_full_D_s0` | done | 0 |
| `train_flat_D_s0` | done | 0 |
| `train_rt1_D_s0` | done | 0 |
| `eval_D_planner_only_s0` | done | 0 |
| `eval_D_P2_hierarchical_s0` | done | 1 |
| `eval_D_P2_flat_s0` | done | 0 |
| `eval_D_P2_rt1_s0` | running | 0 |
| `eval_D_P1_hierarchical_s0` | pending | 0 |
| `eval_D_P1_flat_s0` | pending | 0 |
| `eval_D_P1_rt1_s0` | pending | 0 |
| `eval_D_P1_executor_raw_s0` | pending | 0 |
| `stage_calvin_ABC` | done | 0 |
| `train_executor_ABC_s0` | running | 0 |
| `train_planner_full_ABC_s0` | pending | 0 |
| `train_flat_ABC_s0` | pending | 0 |
| `train_rt1_ABC_s0` | pending | 0 |
| `eval_ABC_planner_only_s0` | pending | 0 |
| `eval_ABC_P2_hierarchical_s0` | pending | 0 |
| `eval_ABC_P2_flat_s0` | pending | 0 |
| `eval_ABC_P2_rt1_s0` | pending | 0 |
| `eval_ABC_P1_hierarchical_s0` | pending | 0 |
| `eval_ABC_P1_flat_s0` | pending | 0 |
| `eval_ABC_P1_rt1_s0` | pending | 0 |
| `eval_ABC_P1_executor_raw_s0` | pending | 0 |
| `download_calvin_full_task_D_D` | pending | 0 |
| `download_calvin_full_task_ABC_D` | pending | 0 |
| `build_rlbench_store_train` | done | 0 |
| `stage_rlbench_store_train` | done | 0 |
| `rlbench_planner_data` | pending | 0 |
| `train_rlbench_executor_s0` | pending | 0 |
| `train_rlbench_flat_s0` | pending | 0 |
| `train_rlbench_planner_s0` | pending | 0 |
| `eval_rlbench_flat_s0` | pending | 0 |
| `eval_rlbench_hierarchical_s0` | pending | 0 |

`state_net.json` belongs to the morning's CPU-runtime session (downloads only); all its jobs are done.

**Time zones:** Colab timestamps (orchestrator.log, job logs, `date` in cells) are **UTC**. The laptop and file
modification times seen through `G:` are local time, **UTC+5:30**. "17:30" in this document = Colab UTC.

### 4.4 Cost so far
- CPU session ~3.5 h (small).
- L4 session ≈ 10 h ≈ 16 CU by 19:00 UTC (1.62 CU/h, billed while the runtime exists, busy or idle).
- CALVIN evaluations dominate the cost (~2.5–3.5 h each on 4×4 envs). Estimate for the whole CALVIN main comparison:
  ~80 CU. Tell the PI before starting anything expensive beyond the approved queue.

## 4.5 Update 2026-09-26 01:15 IST (Entry 36)
- The L4 runtime was lost at ~19:30 UTC during the session handover. Resume by running `VLA_colab.ipynb` cells 1–3
  on a new L4 runtime.
- Running at loss (they resume): `eval_D_P2_rt1_s0` (~900+/1000 chains) and `train_planner_full_ABC_s0` (resume.pt at
  19:29 UTC).
- **ALFRED:** another session wrote an unreviewed pipeline. Its jobs are ON HOLD (hold.txt), and **D19/D20 are PENDING**.
  Next ALFRED step: review + smoke-test that code, then ask the PI about D19/D20.

## 4.6 State at the session end 2026-09-26 ~16:00 UTC (Entries 41–44; supersedes §4.2–§4.3b)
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

## 5. Open issues / things flagged to the PI (not decided; do not act on them unilaterally)
1. **CALVIN planner test is easy by construction** (Entry 31). P2's instruction lists the 5 sub-tasks in order, so
   the planner segments and paraphrase-maps; it does not reason. The planner-only ablation = 1.0.
   Offered: harder planner tests (goal-only instructions, a vision-necessity check via the −vision ablation).
   Awaiting PI.
2. **RLBench training budget:** the trainer default is 20k steps × batch 32 for BOTH executor and flat. No explicit
   PI decision exists; flagged in Entry 31 and in `jobs.py`.
3. **Re-planning quality:** initial plans are perfect, but re-plans after `done` are only 45% exact (Entry 32).
   Hypothesis to test: false-positive `done` from the executor. Analysis TODO: compare planner memory vs oracle
   progress in `results/calvin/D/P2_hierarchical_s0/chains.w*.jsonl` (each chain has `planner_calls` with
   `memory`, `plan`, `oracle_progress`, `symbolic_state`).
4. **RT-1 loss scale:** the pytorch port divides CE by b·t·tokens and then takes a mean. The logged loss ≈ CE/720
   and grad clipping never triggers (Entry 31). RT-1 val loss was flat after 2k steps. Consider whether 27k steps /
   lr 1e-4 is a fair budget; do not change without PI approval (it follows the approved same-frames budget rule).
5. **Full CALVIN zips (D15/D17):** on hold. Download only on days without training (Drive ~750 GB/24 h upload quota).
   Using unlabelled play data in training needs a separate approval.
6. **Renderer policy:** all reported CALVIN evals run on Colab NVIDIA EGL (L4). A different GPU type may render
   different pixels. Keep using L4, or re-validate if forced onto another GPU.
7. **RLBench evaluation is stochastic** (OMPL). Report as is; seeds / episode counts per the PerAct protocol.
7b. **RLBench model design (Entry 42), for the PI:**
   - fixes applied as bug/deviation fixes: harness protocol v2; recipe r2 = the CALVIN recipe's shift augmentation +
     PerAct collision labels; r3 = depth reference at the patch centre;
   - still open, and needing the PI: depth / multi-view inputs (every strong RLBench method uses 3D), the 20k × 32
     budget (item 2), and how to frame RLBench numbers. PerAct's 2D Image-BC baselines score ~0–2%; our 2D executor
     reaches ~0.1 against an expert-replay ceiling of 0.88.
   - close_jar can't be solved by keyframe replay (expert 0/25); consider reporting it with that note.
8. **Python version:** Colab's training Python is 3.13; the laptop's was 3.12. Library versions are pinned
   identically.

## 6. Known pitfalls (each cost time once)
- **Background processes don't see Colab Secrets** → pass `HF_TOKEN` via env (Entry 28).
- **Xet:** `HF_HUB_DISABLE_XET=1` slows HF downloads to ~9 MB/s. Only set it on Windows (Entry 28).
- **Drive FUSE:** a single file reads at ~10 MB/s; parallel readers reach ~170 MB/s. Millions of small files are
  impossible. Keep random-access data on `/content/fast`.
- **Laptop-side logs lag:** Drive-for-desktop copies of Colab logs lag minutes. Read status in Colab.
- **Colab torch add-ons** break transformers imports after pinning torch → setup uninstalls them. The symptom is
  the misleading "Could not import module 'Dinov2Model'" (Entry 30).
- **PyBullet EGL** falls back to llvmpipe unless NVIDIA's EGL vendor file exists (Entry 30).
- **Restored (cached) envs skip PyRep's install hooks**; setup.sh re-applies them (Entry 31).
- **`build_dataset --tasks all`** used to list hidden marker files; fixed (Entry 31).
- **CALVIN eval resumes** from chains in ANY `chains.w*.jsonl` (changing `--nw` mid-run is safe; merge dedupes by
  chain id).
- **CoppeliaSim / EGL teardown** can hang the interpreter; evaluation scripts end with `os._exit(0)`.
- **Never run `du`/`find` over the whole Drive project from a notebook cell**: on the Drive mount it can run for over 30 min.
  The kernel executes cells one at a time, so every later MCP call queues and times out (1800 s idle limit). Only
  the PI can fix it, via Runtime → Interrupt execution; background jobs are unaffected. Check liveness instead via
  new-file timestamps (checkpoints, `state_*.json`); appended logs sync lazily to the laptop's `G:` view.
- **Never diagnose a hung job from the laptop's G: view**: appended files and folder listings lag by HOURS
  (Entry 39). Check on Colab (`colab/recover.py` diagnostics). Only replaced-whole files like `state_*.json` are
  reliable.
- **Notebook interrupts kill notebook-started processes** (Xvfb died once). `colab/ensure_display.sh` (setsid)
  is called by setup and the job scripts; `recover.py` no longer kills jobs by default.
- **Editing `colab/build_env.sh`** changes the env cache key → rebuild (~15 min) unless re-keyed.
- **RLBench fork traps (Entry 42):**
  - `TaskEnvironment.get_task_descriptions()` re-runs `task.init_episode()`: never call it after `reset_to_demo`;
    use the descriptions `reset_to_demo` returns;
  - the fork's `CameraConfig` defaults to `RenderMode.OPENGL3`, but PerAct's data and eval use `OPENGL`: set it for
    every camera;
  - PerAct labels `ignore_collisions` from `demo[keyframe-1]`.
- **Drive for desktop can stall** for 10+ min, even for `state_*.json` (seen 17:00 IST, Entry 42). If G: timestamps
  stop moving, read status through the bridge instead.
- **Colab notebook tabs:** after a bridge restart, `colab_connect` opens a NEW tab. Ask the PI to close the old
  ones; two tabs of one notebook can conflict on save.

## 7. Working rules from the PI (also in the agent memory)
- Never swap benchmarks or change methodology without approval; investigate, then propose (memory
  `benchmark-fidelity`).
- Breadth-first; every long job resumable via one orchestrator (memory `resumable-compute`; D10, D11).
- Report outcomes faithfully, including failures, and log everything in `RESEARCH_LOG.md` (append-only; entry
  numbers continue from 34).
- Before expensive compute: give a cost estimate. CU is finite (200 total).
- The PI prefers being asked concise multiple-choice questions for real decisions.

## 8. Key numbers for sanity checks
- **CALVIN:**
  - D→D: 5,124 train / 1,011 val windows. ABC→D: 17,870 train.
  - Official eval: 1000 chains × 5, EP_LEN 360.
  - Executor budget 40k (D) / 60k (ABC) steps × 64 samples; RT-1 27k / 40k steps; planner 3 epochs.
- **L4 throughput:** executor ~330–400 samples/s; RT-1 ~34 seq/s.
- **CALVIN eval:** P2 hierarchical ~41 s/chain/worker, flat ~33, RT-1 ~50, with 4 workers × 4 envs.
- **RLBench:** eval ~13–60 s per episode per worker; 6 workers.

## 9. Ending a Claude session and starting a new one (the PI does this; Colab keeps working)

**Closing Claude Code does NOT affect Colab.** The orchestrator and its jobs are background processes on the Colab VM.
They keep running as long as the Colab **runtime** exists.

### 9.1 Before closing the old session (since Entry 41: nothing special)
1. Make sure no notebook cell is still running a long command. Bridge cells are short; a stuck one blocks later
   cells, and only the PI can fix it (Runtime → Interrupt execution).
2. The keep-alive is the **bridge** (`colab_bridge`): it runs the `[cell:status]` cell every 20 min while the tab is
   connected, and that cell releases the runtime once the orchestrator has exited. No foreground keep-alive cell is
   needed. The old `colab/keepalive.py` is only a fallback for when the bridge is down: it blocks the kernel.
3. Leave the browser tab open and the laptop awake. Closing the tab can end the runtime after a while.

### 9.2 Limits to expect
- A Colab Pro runtime lives **at most ~24 h**. The current one (16d45fb23f4b) started 19:50 UTC 2026-09-25, so
  expect it to end around **19:50 UTC 2026-09-26 (01:20 IST 09-27)**. After that, jobs in progress stop.
- Nothing is lost when the runtime ends: checkpoints every ≤1000 steps, finished eval chains, and completion flags
  are all on Drive. Restart per §3; the orchestrator skips done jobs and resumes the rest.
- Local SSD data (`/content/fast`: staged CALVIN shards, RLBench store, unpacked PerAct test split) is lost with
  the runtime. The staging jobs and `rlbench_eval.sh` re-create it automatically.
- The status-cell auto-release only fires when the orchestrator exits. The remaining queue (CALVIN ABC evals,
  RLBench) is much longer than the 24 h limit, so in practice the runtime ends by the 24 h limit first.

### 9.3 First steps for the NEW Claude session
1. Read this file, then `RESEARCH_LOG.md` from Entry 25.
2. No keep-alive cell to interrupt any more (Entry 41).
3. `mcp__colab__colab_status` (bridge, §2; start it with `colab_bridge/start_bridge.ps1` if the call fails), then
   `mcp__colab__colab_run(code='', cell_tag='status')`, or a short custom cell (NO `du`/`find` over Drive):
   ```python
   import json; P='/content/drive/MyDrive/VLA-project'
   st=json.load(open(f'{P}/runs/orchestrator/state_gpu-cpu-prep-net.json'))
   print({k:v['status'] for k,v in st.items() if v['status']!='done'})
   ```
   If `/content/drive` is missing, the runtime was recycled: remount and follow §3 (setup + orchestrator).
4. Liveness without Colab: on the laptop, look at new-file timestamps under `G:\My Drive\VLA-project\runs\…`
   (`ckpt_last.pt`, `state_*.json`). Remember the UTC vs IST (+5:30) difference.
5. Nothing to restart at the end: the bridge keeps the tab alive across Claude sessions.
