#!/usr/bin/env bash
# Runs bench_calvin.py with GPU EGL (Mesa d3d12) and CPU TinyRenderer (unfiltered output, 10 min cap each)
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
cd /mnt/d/VLA-/feasibility/calvin
for mode in ${@:-egl noegl}; do echo "===== $mode"; timeout 600 ~/mamba/envs/calvin/bin/python -u bench_calvin.py $mode 2>&1 | grep --line-buffered -vE "^\s*$|argv"; done
