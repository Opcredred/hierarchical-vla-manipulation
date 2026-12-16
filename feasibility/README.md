# feasibility/ — benchmark feasibility probes

Scripts used to test whether each proposal benchmark runs on this machine. Results are
summarised in `docs/BENCHMARK_FEASIBILITY.md` and the research log (Entries 2–3).
All `.sh` scripts run inside WSL: `wsl -d Ubuntu -- bash /mnt/d/VLA-/feasibility/<path>`.

| File | Purpose |
|------|---------|
| `probe_wsl_gl.sh` | Reports WSL user/sudo, installed Mesa/Vulkan packages, GL tools |
| `install_micromamba.sh` | Installs user-space micromamba (`~/micromamba-bin`, envs in `~/mamba`); no sudo |
| `probe_gl.py` | Creates GLX and EGL OpenGL contexts via moderngl, prints the renderer |
| `run_probe_gl.sh` / `run_probe_gl_d3d12.sh` | Runs `probe_gl.py` with default Mesa (llvmpipe, CPU) / forced d3d12 (GPU) |
| `calvin/setup_calvin.sh` | Env `calvin` (py3.8), clones CALVIN + calvin_env, numpy pin, downloads debug split |
| `calvin/fix_numpy.sh` | Applies the `numpy<1.24` pin to an existing env |
| `calvin/smoke_calvin.py` + `run_smoke_calvin.sh` | Builds env, replays a demo, checks the task oracle, saves frames (`smoke_frames_*.png`) |
| `calvin/bench_calvin.py` + `run_bench_calvin.sh` | Times env creation, file I/O (/mnt/d vs ext4), pure `env.step` |
| `calvin/size_partial_calvin.py` | Reads the remote CALVIN zip via HTTP ranges, counts annotated frames, saves annotation indices |
| `rlbench/setup_rlbench.sh` | CoppeliaSim V4.1.0, env `rlbench` (py3.10 + conda gcc), PyRep, RLBench |
| `rlbench/fix_xkb.sh` | Copies missing X/xcb libs for CoppeliaSim's Qt plugin into `~/rlbench_syslibs` |
| `rlbench/diag_qt.sh` | Lists libs the Qt xcb plugin can't find |
| `rlbench/smoke_rlbench.py` | Headless launch, 3 tasks, live demo generation, step throughput |
| `rlbench/run_smoke_rlbench.sh` / `run_smoke_rlbench_llvmpipe.sh` | Runs it with GPU GL (segfaults) / CPU llvmpipe GL (works) |
| `robothor/setup_and_test_thor.sh` + `smoke_thor.py` | Env `thor` (ai2thor 5.0.0); RoboTHOR + iTHOR kitchen/bathroom launch, throughput, interaction |
| `*.log` | Raw output of the runs above |
