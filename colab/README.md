# colab/: running the project on Google Colab (decisions D12–D18)

All compute runs on Colab; Google Drive (`My Drive/VLA-project`) holds everything persistent. The laptop only
edits code and mirrors it to Drive with `scripts/sync_code_to_drive.ps1`. Full procedure, state and pitfalls:
`docs/HANDOFF.md`.

| File | Purpose |
|------|---------|
| `VLA_colab.ipynb` | Snapshot of the live notebook `My Drive/VLA-project/repo/colab/VLA_colab.ipynb` (edited in Colab through the persistent bridge `colab_bridge/`; the code mirror skips `*.ipynb`). Tagged one-line cells: mount, setup_start, setup_status, orch_start, status, refresh_code, orch_stop, scratch (Entry 41). `VLA_colab.pre-bridge.ipynb` = the old version |
| `nb.py` | Logic behind the cells: setup and orchestrator started in the background (setsid), `status()` (also the bridge's keep-alive tick; auto-releases the runtime 2 ticks after the orchestrator exits), `refresh_code()` (rsync + orchestrator restart; jobs are re-adopted). `orch_start()` uses parallel slots `gpu=2,cpu=2,prep=2` on a GPU runtime (Entry 43) |
| `setup.sh` | Per-session setup, idempotent, logs to `runs/colab_logs/`. 9 steps: code copy; apt; training-python pins (torch 2.14.0+cu126, torchvision 0.29.0, transformers 5.17.0) + removal of Colab's mismatched torch add-ons; third-party repos at pinned commits; CoppeliaSim + PyRep install fixes (`libcoppeliaSim.so.1`, PyRep's add-on lua, `allowOldEduRelease`); envs from the Drive cache; HF weights; NVIDIA EGL registration + Xvfb `:99`; CALVIN staging |
| `build_env.sh` | Builds one py3.8 simulator env (`calvin`, `rlbench` = PerAct fork, `alfred`). Its md5 prefix keys the env cache on Drive (`envs/<env>-<key>.tar.zst`) |
| `env.sh` | `bash colab/env.sh <calvin|rlbench|alfred> <python args>`: python inside a simulator env with the right variables |
| `vars.sh` | Shared variables (`HVLA_PROJECT`, `HVLA_FAST`, `HVLA_THIRD_PARTY`, `HF_HOME`, `HVLA_EGL`) |
| `stage_fast.sh [split]` | CALVIN shards Drive → local SSD with 16 parallel readers, every file size verified, `.staged` marker (orchestrator job `stage_calvin_*`) |
| `stage_peract.sh <split>` | Unpacks a PerAct-18 split to the local SSD (zips from HF via xet; Drive copy as fallback), per-task markers |
| `prep_rlbench.sh <split>` | RLBench keyframe prep task by task: fetch zip → unzip → `hvla.rlbench.build_dataset --tasks t` → (train) delete the unpacked files |
| `calvin_vec_eval.sh` | CALVIN evaluation driver (N processes × K envs, then merge → summary.json) |
| `rlbench_eval.sh` | RLBench evaluation driver (stage the test split, N CoppeliaSim workers split the 18 tasks, merge → summary.json). Protocol v2 since Entry 42; `--agent expert` = harness check |
| `download_alfred_json.sh` | ALFRED `json_2.1.0` → Drive |
| `download_calvin_full.sh` | Full CALVIN split zips → Drive (D15; on hold per D17) |

Drive layout (`My Drive/VLA-project`):
- `repo/`: code mirror.
- `archive/`: raw data: `calvin/`, `calvin_full/`, `rlbench/peract_zips/`, `alfred/`, `installers/`.
- `data/`: derived data: labels, planner data, RLBench keyframes/store, metadata.
- `runs/`: checkpoints, orchestrator state + logs, `colab_logs/`.
- `results/`: evaluation outputs.
- `envs/`: cached simulator env tarballs.

Paths are resolved by `hvla/paths.py` (auto-detects laptop / WSL / Colab).

`keepalive.py` and `recover.py` are fallbacks from before the bridge (Entries 35, 39); `keepalive.py` blocks the kernel.
