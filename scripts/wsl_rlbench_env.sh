#!/usr/bin/env bash
# Run a python module/script inside the WSL 'rlbench_peract' env (PerAct's RLBench fork, CoppeliaSim 4.1),
# with CoppeliaSim library paths, the xcb libs provided without sudo (feasibility/rlbench/fix_xkb.sh),
# CPU software GL (the GPU d3d12 path segfaults inside CoppeliaSim 4.1; see docs/BENCHMARK_FEASIBILITY.md)
# and hvla importable.
# Usage: wsl -d Ubuntu -- bash /mnt/d/VLA-/scripts/wsl_rlbench_env.sh -m hvla.tools.inspect_peract_episode <dir>
export COPPELIASIM_ROOT=/mnt/d/VLA-/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
export LD_LIBRARY_PATH=$COPPELIASIM_ROOT:$HOME/rlbench_syslibs:$LD_LIBRARY_PATH
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT DISPLAY=:0
export PYTHONPATH=/mnt/d/VLA-:$PYTHONPATH PYTHONUNBUFFERED=1
export HF_HOME=/mnt/d/VLA-/.hf_cache HF_HUB_OFFLINE=1   # project-local pretrained weights, no network
cd /mnt/d/VLA-
exec ~/mamba/envs/rlbench_peract/bin/python "$@"
