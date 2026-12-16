#!/usr/bin/env bash
# Recreate env 'rlbench_peract' from scratch (after the disk-full incident corrupted files in it, Entry 23):
# PerAct RLBench fork (editable) + PyRep + inference deps, all without pip caching.
set -e
rm -rf ~/mamba/envs/rlbench_peract
export PIP_NO_CACHE_DIR=1
bash /mnt/d/VLA-/scripts/setup_rlbench_peract.sh || true      # its last import check fails on the fork's setup.py
export COPPELIASIM_ROOT=/mnt/d/VLA-/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04 LD_LIBRARY_PATH=/mnt/d/VLA-/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
PY=~/mamba/envs/rlbench_peract/bin/python
$PY -m pip uninstall -y -q rlbench
$PY -m pip install -q -e /mnt/d/VLA-/third_party/RLBench_peract
bash /mnt/d/VLA-/scripts/setup_rlbench_eval_deps.sh
bash /mnt/d/VLA-/scripts/wsl_rlbench_env.sh -c "import rlbench, torch; from rlbench.tasks import PlaceWineAtRackLocation; from rlbench.action_modes.action_mode import MoveArmThenGripper; print('rlbench_peract OK, torch', torch.__version__, torch.cuda.is_available())"
