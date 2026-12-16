#!/usr/bin/env bash
# Run a python module inside the WSL 'alfred' env (AI2-THOR 2.1.0 + ALFRED) on the WSLg X display with GPU GL
# (Mesa d3d12), ALFRED_ROOT set and hvla importable.
# Usage: wsl -d Ubuntu -- bash /mnt/d/VLA-/scripts/wsl_alfred_env.sh -m hvla.alfred.render --split train
export DISPLAY=:0 LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export ALFRED_ROOT=/mnt/d/VLA-/third_party/alfred
export PYTHONPATH=/mnt/d/VLA-:$ALFRED_ROOT:$ALFRED_ROOT/gen:$PYTHONPATH PYTHONUNBUFFERED=1
export HF_HOME=/mnt/d/VLA-/.hf_cache HF_HUB_OFFLINE=1
cd $ALFRED_ROOT
exec ~/mamba/envs/alfred/bin/python "$@"
