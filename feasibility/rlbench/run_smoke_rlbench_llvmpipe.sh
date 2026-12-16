#!/usr/bin/env bash
# Runs smoke_rlbench.py with CoppeliaSim env vars + CPU software GL (llvmpipe) on the WSLg display
export COPPELIASIM_ROOT=/mnt/d/VLA-/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
export LD_LIBRARY_PATH=$COPPELIASIM_ROOT:$HOME/rlbench_syslibs:/usr/lib/wsl/lib:$LD_LIBRARY_PATH   # rlbench_syslibs: see fix_xkb.sh
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
export DISPLAY=:0   # no GALLIUM_DRIVER -> Mesa llvmpipe (CPU) GL; d3d12 GPU GL segfaults inside CoppeliaSim 4.1
PY=~/mamba/envs/rlbench/bin/python
$PY -m pip install -q gymnasium
cd /tmp   # avoid importing the source checkout instead of the installed package
timeout 1500 $PY -u /mnt/d/VLA-/feasibility/rlbench/smoke_rlbench.py 2>&1 | grep -vE "^\s*$" | tail -40
