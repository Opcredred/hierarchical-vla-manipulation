#!/usr/bin/env bash
# Finish (re)building env 'rlbench_peract' step by step (no set -e; each step reports its result).
export MAMBA_ROOT_PREFIX=~/mamba PIP_NO_CACHE_DIR=1
CS=/mnt/d/VLA-/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
export COPPELIASIM_ROOT=$CS LD_LIBRARY_PATH=$CS:$LD_LIBRARY_PATH QT_QPA_PLATFORM_PLUGIN_PATH=$CS
export CC=~/mamba/envs/rlbench_peract/bin/x86_64-conda-linux-gnu-gcc CXX=~/mamba/envs/rlbench_peract/bin/x86_64-conda-linux-gnu-g++
PY=~/mamba/envs/rlbench_peract/bin/python
[ -x $PY ] || ~/micromamba-bin/bin/micromamba create -y -n rlbench_peract -c conda-forge python=3.8 pip git gcc gxx cffi libxkbcommon libxcb >/dev/null 2>&1
echo "step1 env: $($PY --version 2>&1)"
cd /mnt/d/VLA-/third_party/PyRep && $PY -m pip install -q -r requirements.txt && $PY -m pip install -q . ; echo "step2 pyrep rc=$?"
$PY -m pip install -q -e /mnt/d/VLA-/third_party/RLBench_peract; echo "step3 rlbench(peract, editable) rc=$?"
$PY -m pip install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121; echo "step4 torch rc=$?"
$PY -m pip install -q "transformers==4.46.3" safetensors scipy pyyaml zstandard; echo "step5 deps rc=$?"
cd /tmp && $PY -c "import rlbench, torch, transformers; from rlbench.tasks import PlaceWineAtRackLocation; from rlbench.action_modes.action_mode import MoveArmThenGripper; print('rlbench_peract OK, torch', torch.__version__, torch.cuda.is_available(), 'transformers', transformers.__version__)"
