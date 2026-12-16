#!/usr/bin/env bash
# Replays official ALFRED expert trajectories (valid_seen + train) in THOR 2.1.0 with GPU GL
export DISPLAY=:0 LD_LIBRARY_PATH=/usr/lib/wsl/lib GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export ALFRED_ROOT=/mnt/d/VLA-/third_party/alfred
PY=~/mamba/envs/alfred/bin/python
cd $ALFRED_ROOT
for s in valid_seen train; do
  timeout 1800 $PY -u /mnt/d/VLA-/feasibility/alfred/replay_expert.py --split $s --n 8 2>&1 | grep -E "trajectories|steps=|RESULT|Error|Traceback|error" | head -30
done
