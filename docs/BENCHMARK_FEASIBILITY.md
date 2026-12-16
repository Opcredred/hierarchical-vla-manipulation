# Benchmark Feasibility Report (CALVIN, RLBench, RoboTHOR) on this machine

Date: 2026-09-24. Status: **investigation complete; awaiting PI approval on the open
decisions in §5**. No experiments have been run yet, and no benchmark has been substituted.

Machine: RTX 4050 Laptop 6 GB · i5-13420H · 16 GB RAM (WSL gets ~7.7 GB by default) ·
Windows 11 + WSL2 Ubuntu 24.04 (no passwordless sudo) · D: ~45 GB free, C: ~27 GB free
(the WSL disk image lives on C:).
Dataset SSD (added 2026-09-25): `E:\VLA-DATASET`, USB, NTFS, **223.5 GB free**; measured
(`feasibility/probe_ssd*.ps1`) **~16 MB/s sequential write, ~39 MB/s uncached read, ~47 small
files/s**. It can disconnect, so downloads must be resumable and verified, and hot training copies
live on D:/WSL ext4.

All probe scripts and raw logs are in `feasibility/`; see `feasibility/README.md` for a file map.

---

## 1. Summary

| Benchmark | Runs locally? | How | Measured throughput | Main cost / limit |
|-----------|---------------|-----|---------------------|-------------------|
| **CALVIN** (PyBullet) | **Yes** | WSL, env `calvin` (py3.8), PyBullet **EGL on GPU** (Mesa d3d12) | ~18 sim steps/s with static 200² + gripper 84² cameras | Full D→D split is 177 GB and doesn't fit; a partial download works (see §2) |
| **RLBench** (CoppeliaSim 4.1 + PyRep) | **Yes** | WSL, env `rlbench` (py3.10), headless, **CPU software GL (llvmpipe)** | 5–10 steps/s at 128² front camera; live demos 6 s (reach), 31 s (stack 2 blocks), 385 s (put all groceries) | Long-horizon demo generation is slow; GPU GL segfaults |
| **RoboTHOR / AI2-THOR 5.0** (Unity) | **Yes** | WSL, env `thor` (py3.10), Linux64 player on WSLg X display, **GPU GL** | 32–41 steps/s at 224²; Open/Pickup work | Needs a logged-in Windows session (WSLg display) |

No benchmark is blocked. Every one needed workarounds (below), and the proposal's
cross-benchmark protocol raises a methodological question that needs a decision (§5).

---

## 2. CALVIN — details

**Works.** `feasibility/calvin/smoke_calvin.py` builds the official env from the debug
split's own hydra config, resets to a recorded state, replays the recorded 65 actions of
annotation 0 (`lift_red_block_table`), and the **official task oracle confirms the subtask
completed**. The rendered frames match the dataset (`feasibility/calvin/smoke_frames_egl.png`).

Workarounds applied:
- No Windows PyBullet wheel for py3.12, so CALVIN runs in WSL.
- `numpy<1.24` pin (CALVIN/tacto use the removed `np.int` alias).
- GPU rendering: `GALLIUM_DRIVER=d3d12`, `LD_LIBRARY_PATH=/usr/lib/wsl/lib`; PyBullet's EGL
  plugin then reports `D3D12 (NVIDIA GeForce RTX 4050 Laptop GPU)`.
- The process stalls on exit (EGL teardown), so scripts must end with `os._exit(0)`.
- Reading frame files from `/mnt/d` costs 22 ms/file versus ~0.6 ms on WSL ext4, so training
  data must be repacked (e.g. into one array/LMDB file) rather than read file-by-file.

Throughput (`feasibility/calvin/bench_calvin.py`): ~18 steps/s including rendering.
Official evaluation = 1000 five-task chains, ≤360 steps per subtask:
worst case 1.8 M steps (~29 h single process), typical ~10 h. Parallel workers (≈4 fit in
RAM) cut this to roughly 3–7 h per model. A reduced evaluation (e.g. 200 chains) is ~1–2 h.

Data options (`feasibility/calvin/size_partial_calvin.py`, uses HTTP range requests):

| Option | Content | Download | Disk after repacking |
|--------|---------|----------|----------------------|
| debug split (already downloaded) | only 9 train / 8 val annotated windows (6 tasks); 1.3 GB. Enough for smoke tests only, **not for training** | done | 1.3 GB |
| **D→D, language-annotated windows only** | train: 5,124 windows, 34 tasks, 195,271 unique frames; val: 1,011 windows, 36,239 frames | ~57 GB + 10.5 GB (~1.7 h at 11 MB/s) | ~5–8 GB (RGB static+gripper, actions, robot/scene obs) |
| **ABC→D, language-annotated windows only** (CALVIN's generalization benchmark: train scenes A/B/C, test unseen scene D) | train: 17,870 windows, 34 tasks, 674,946 unique frames | ~198 GB (~5 h at 11 MB/s) | ~20–30 GB stripped (RGB static+gripper, actions, robot/scene obs; depth/tactile dropped) |
| full D→D (incl. unlabelled play data) | 177 GB | fits on the dataset SSD raw (not on D:) | 177 GB |
| full ABC→D / ABCD→D | 555 / 704 GB | does not fit even on the SSD | — |
| HF `StarCycle/calvin_lmdb` | GR-1-format LMDB (+ GR-1 checkpoints) | 22 GB | 22 GB |

The annotation indices for D→D are saved at `data/calvin/task_D_D_{training,validation}_auto_lang_ann.npy`.
Note: CALVIN's "language-annotated windows" are ~1% of the play data. Standard
language-conditioned CALVIN baselines train on exactly these, so the partial download
covers what a language-conditioned policy normally uses.

---

## 3. RLBench — details

**Works (CPU rendering).** `feasibility/rlbench/smoke_rlbench.py` launches CoppeliaSim
headless, resets ReachTarget, StackBlocks and PutAllGroceriesInCupboard, and generates a
live expert demo for each (lengths 58 / 272 / 1903 steps).

Workarounds applied:
- `x86_64-conda-linux-gnu-gcc` from conda-forge plus conda `cffi` (no system gcc, no sudo) to build PyRep.
- CoppeliaSim's Qt xcb plugin needed `libxkbcommon-x11.so.0` and `libxcb-xkb.so.1`, which are
  missing on the system; they were copied from conda-forge into `~/rlbench_syslibs`
  (`feasibility/rlbench/fix_xkb.sh`).
- `gymnasium` installed manually (missing from RLBench's install requirements).
- **GPU GL (Mesa d3d12) segfaults in `libgallium` at the first camera render**; CPU llvmpipe
  works. A segfault in Qt teardown at `env.shutdown()` is harmless (after all work).

Cost: long-horizon demos are slow (≈6.5 min for one 1,900-step grocery demo). 100 demos
of such a task ≈ 11 h single-process, ~3 h with 4 parallel processes. Short/medium tasks
take seconds to ~30 s each. Pre-generated alternative: HF `rjgpinel/RLBench-18Task`
(5.8 GB, PerAct 18-task set; the raw 118 GB `hqfang/rlbench-18-tasks` doesn't fit).

---

## 4. RoboTHOR / AI2-THOR — details

**Works (GPU rendering).** `feasibility/robothor/smoke_thor.py`: the Linux64 Unity player
launches in 8.6 s on the WSLg display with GPU GL. At 224×224: RoboTHOR `FloorPlan_Train1_1`
32 steps/s, iTHOR kitchen `FloorPlan1` 33 steps/s, iTHOR bathroom `FloorPlan401` 41 steps/s.
`OpenObject` and `PickupObject` succeed.

Notes:
- AI2-THOR has no Windows player, so it runs in WSL. The headless CloudRendering (Vulkan) build
  downloaded but produced no result; not needed since Linux64 works.
- AI2-THOR exposes discrete high-level actions (MoveAhead, RotateLeft, PickupObject,
  OpenObject, ...), not continuous arm control. The locobot RoboTHOR agent cannot manipulate;
  the iTHOR "default" agent can.
- iTHOR has kitchens (FloorPlan1–30) and **bathrooms (FloorPlan401–430)**, which matches the
  proposal's kitchen→bathroom generalization example exactly.

---

## 4b. ALFRED (AI2-THOR 2.1.0), added 2026-09-25 after PI decision D6

**Works (GPU rendering).** Env `alfred` (py3.8, `ai2thor==2.1.0`, `flask/Werkzeug==2.0.3` as
pinned by ALFRED), ALFRED repo `third_party/alfred` @ f91f4c0.
- `feasibility/alfred/smoke_thor210.py`: THOR 2.1.0 player (build `thor-201909061227`, 390 MB)
  starts on the WSLg display; ALFRED's `check_thor` passes; 300×300 frames at **11–13 steps/s
  (GPU d3d12)** and 5.6–6.2 steps/s (CPU llvmpipe), kitchen FloorPlan1 and bathroom FloorPlan401.
- `feasibility/alfred/replay_expert.py` (the decisive test): replays **official expert
  trajectories** using the same calls as ALFRED's `gen/scripts/augment_trajectories.py`.
  **16/16 (8 valid_seen + 8 train) satisfy ALFRED's own PDDL goal checker with 0 failed actions**,
  covering kitchens, living rooms, bedrooms, bathrooms and the task types pick&place, two-object,
  heat, cool and look-at-in-light. ~5.8 steps/s including scene resets (with downloads running).
- Data on SSD: `E:\VLA-DATASET\alfred\json_2.1.0` (train 6,574 trajectories; valid_seen 251;
  valid_unseen and tests present). `json_feat` (17.8 GB) / `full` (116 GB) not downloaded.
- Cost note: validation evaluation = 820 (seen) + 821 (unseen) episodes × ≤1000 steps. At ~6–12
  steps/s that is several hours per model; parallel THOR processes can reduce it.

---

## 5. Methodological issues that need a PI decision

1. **Cross-benchmark protocol.** The proposal trains on CALVIN demos and tests on RLBench
   and RoboTHOR. The three differ in scenes, cameras, embodiment and action space:
   CALVIN = 7-DoF relative end-effector deltas; RLBench = Panda joint/EE control;
   RoboTHOR = discrete navigation/interaction actions. A CALVIN-trained executor cannot
   emit RoboTHOR actions at all, and zero-shot CALVIN→RLBench transfer is expected to be ≈0%.
   Options: (A) train the executor on each benchmark's own demos (CALVIN data; RLBench
   auto-generated demos; THOR expert trajectories), keeping the same planner/executor
   architecture and training recipe everywhere; (B) literal protocol: CALVIN-only training,
   zero-shot tests; (C) both (A as the main result, B reported as a transfer test).
2. **CALVIN data amount** (§2 table).
3. **Baselines.** RT-1: no official PyTorch weights for this action space, so it would be
   *reimplemented* and trained on the same data (standard practice). **RT-2 and PaLM-E: weights
   are not public**, so they can't be run. Open alternatives that fit 6 GB: SmolVLA (450 M,
   fine-tunable), VLA-Adapter (Qwen2.5-0.5B based; CALVIN checkpoint on HF), MiniVLA (1 B).
   OpenVLA-7B could run 4-bit inference only (no fine-tuning). CLIP-RT: weights repo not
   reachable on HF (needs a check on GitHub). Pretrained CALVIN reference models: GR-1,
   RoboFlamingo, 3D Diffuser Actor, X-VLA.
4. **RoboTHOR task source.** RoboTHOR itself only ships ObjectNav (single-step navigation).
   Multi-step, language-instructed household tasks need a task set: (a) ALFRED (built on
   AI2-THOR, expert demos + PDDL subgoal annotations that directly give the "expert-made
   task breakdowns" for subgoal validity; but it pins ai2thor 2.1.0), or (b) a scripted
   multi-step task suite generated in RoboTHOR/iTHOR scenes with AI2-THOR 5.0 (expert via
   THOR metadata + shortest-path planner).
5. **Evaluation scale** (compute): CALVIN 1000 chains is feasible but ~3–10 h per model;
   a reduced number of chains would be a partial evaluation and must be labelled as such.
6. **System config**: raising WSL memory (`%USERPROFILE%\.wslconfig`) and/or moving the WSL
   disk to D: would help but changes machine settings, so it needs approval.

## Update 2026-09-26: measured on Google Colab (L4 runtime, 12 vCPU, 53 GB RAM, 23 GB VRAM)
| benchmark | how it runs on Colab | measured |
|---|---|---|
| CALVIN | PyBullet with NVIDIA EGL (vendor file registered by setup.sh); 4 processes × 4 envs | 33–50 s per chain per worker; ~2.5–3.5 h per 1000-chain eval |
| RLBench | CoppeliaSim 4.1 on Xvfb :99, **RenderMode.OPENGL** (PerAct's; OPENGL3 differs from the data, Entry 42); 4 workers | ~25–60 min per 450-episode eval; expert keyframe replay 0.882 |
| ALFRED | AI2-THOR 2.1.0 on Xvfb :99 = **software GL** | ~3.7 s per frame (under full CPU load): too slow for the ~6.6k-trajectory train render; needs a GPU X display (FUTURE_PLAN Q1) |
| Training | system python 3.13, torch 2.14 cu126, bf16 | RLBench executor ~215–250 samples/s (GPU-bound); CALVIN executor ~330–400 samples/s |
