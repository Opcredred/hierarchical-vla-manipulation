#!/usr/bin/env bash
# ALFRED feasibility: can AI2-THOR 2.1.0 (the version ALFRED pins) run in WSL?
#  - env 'alfred' (python 3.8; ai2thor==2.1.0 with the flask/werkzeug pins from ALFRED's requirements.txt)
#  - clones ALFRED (askforalfred/alfred) into D:\VLA-\third_party\alfred
#  - runs smoke_thor210.py on the WSLg X display, GPU GL (d3d12) first, then CPU llvmpipe
# Run: wsl -d Ubuntu -- bash /mnt/d/VLA-/feasibility/alfred/setup_and_test_thor210.sh
export MAMBA_ROOT_PREFIX=~/mamba
MM=~/micromamba-bin/bin/micromamba
TP=/mnt/d/VLA-/third_party
[ -d ~/mamba/envs/alfred ] || $MM create -y -n alfred -c conda-forge python=3.8 pip git >/dev/null 2>&1
PY=~/mamba/envs/alfred/bin/python
$PY -m pip install -q ai2thor==2.1.0 "flask==2.0.3" "Werkzeug==2.0.3" numpy pillow opencv-python-headless networkx 2>&1 | tail -2
[ -d $TP/alfred ] || ~/mamba/envs/alfred/bin/git clone -q https://github.com/askforalfred/alfred.git $TP/alfred
echo "alfred commit: $(cd $TP/alfred && ~/mamba/envs/alfred/bin/git rev-parse HEAD)"
cd /tmp
echo "===== THOR 2.1.0, GPU GL via d3d12"
DISPLAY=:0 LD_LIBRARY_PATH=/usr/lib/wsl/lib GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA \
  timeout 1200 $PY -u /mnt/d/VLA-/feasibility/alfred/smoke_thor210.py 2>&1 | grep -vE "^\s*$" | tail -15
echo "===== THOR 2.1.0, CPU llvmpipe"
DISPLAY=:0 timeout 900 $PY -u /mnt/d/VLA-/feasibility/alfred/smoke_thor210.py 2>&1 | grep -vE "^\s*$" | tail -15
echo "== missing libs of the 2.1.0 player:"
for f in $(find ~/.ai2thor/releases -maxdepth 2 -name "*.x86_64" 2>/dev/null | grep -v "thor-2021\|thor-2022\|thor-2023\|thor-2024"); do echo "$f"; ldd "$f" | grep "not found"; done
