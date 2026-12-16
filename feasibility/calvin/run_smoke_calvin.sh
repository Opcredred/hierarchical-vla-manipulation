#!/usr/bin/env bash
# Runs smoke_calvin.py twice: PyBullet EGL renderer (GPU via Mesa d3d12) and CPU TinyRenderer.
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
PY=~/mamba/envs/calvin/bin/python
cd /mnt/d/VLA-/feasibility/calvin
for mode in egl noegl; do
  echo "===== mode=$mode"
  timeout 900 $PY smoke_calvin.py $mode 2>&1 | grep -vE "^\s*$|argv\[|pybullet build time" | tail -20
done
