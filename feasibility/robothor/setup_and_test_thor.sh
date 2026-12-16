#!/usr/bin/env bash
# AI2-THOR/RoboTHOR feasibility: env 'thor' (python 3.10 + ai2thor 5.0.0), then smoke tests.
# Unity builds are downloaded by ai2thor into ~/.ai2thor on first launch.
# Run: wsl -d Ubuntu -- bash /mnt/d/VLA-/feasibility/robothor/setup_and_test_thor.sh
export MAMBA_ROOT_PREFIX=~/mamba
MM=~/micromamba-bin/bin/micromamba
[ -d ~/mamba/envs/thor ] || $MM create -y -n thor -c conda-forge python=3.10 pip >/dev/null
PY=~/mamba/envs/thor/bin/python
$PY -m pip install -q ai2thor==5.0.0
# GPU OpenGL through Mesa d3d12 on the WSLg X server (see feasibility/run_probe_gl_d3d12.sh)
export DISPLAY=:0 LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
echo "===== Linux64 (X11, GL via d3d12)"
timeout 1500 $PY /mnt/d/VLA-/feasibility/robothor/smoke_thor.py Linux64 2>&1 | grep -vE "^\s*$" | tail -25
echo "===== CloudRendering (headless Vulkan)"
timeout 900 $PY /mnt/d/VLA-/feasibility/robothor/smoke_thor.py CloudRendering 2>&1 | grep -vE "^\s*$" | tail -15
echo "== missing libs for downloaded Unity players:"
for f in $(find ~/.ai2thor/releases -maxdepth 2 -name "*.x86_64" 2>/dev/null); do echo "$f"; ldd "$f" | grep "not found"; done
