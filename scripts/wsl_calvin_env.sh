#!/usr/bin/env bash
# Run a python module/script inside the WSL 'calvin' env with GPU GL (Mesa d3d12) and hvla importable.
# Usage: wsl -d Ubuntu -- bash /mnt/d/VLA-/scripts/wsl_calvin_env.sh -m hvla.tools.inspect_calvin_info
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export PYTHONPATH=/mnt/d/VLA-:$PYTHONPATH PYTHONUNBUFFERED=1
export HF_HOME=/mnt/d/VLA-/.hf_cache HF_HUB_OFFLINE=1   # project-local pretrained weights, no network
cd /mnt/d/VLA-
exec ~/mamba/envs/calvin/bin/python "$@"
