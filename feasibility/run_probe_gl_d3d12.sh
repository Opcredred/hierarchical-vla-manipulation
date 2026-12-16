#!/usr/bin/env bash
# Same GL probe, but forcing Mesa's d3d12 gallium driver (GPU via DirectX 12 on WSL)
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
~/mamba/envs/probe/bin/python /mnt/d/VLA-/feasibility/probe_gl.py
