#!/usr/bin/env bash
# Build one simulator env on Colab (micromamba, python 3.8), mirroring the laptop envs:
#   calvin   = scripts/setup_calvin_eval_env.sh + feasibility/calvin/setup_calvin.sh
#   rlbench  = scripts/setup_rlbench_peract.sh + scripts/setup_rlbench_eval_deps.sh
#   alfred   = feasibility/alfred/setup_and_test_thor210.sh + torch/transformers for our models
# Requires the third-party checkouts (colab/setup.sh clones them). Colab has root and apt, so none of the laptop's
# no-sudo workarounds are needed. Usage: bash colab/build_env.sh <env>
set -e
source /content/repo/colab/vars.sh
export PIP_NO_CACHE_DIR=1
MM=$MAMBA_ROOT_PREFIX/bin/micromamba
TP=$HVLA_THIRD_PARTY
TORCH="torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121"
ENV=$1
case $ENV in
  calvin)
    $MM create -y -n calvin -c conda-forge python=3.8 pip pyhash cmake >/dev/null
    PIP="$MAMBA_ROOT_PREFIX/envs/calvin/bin/python -m pip"
    $PIP install -q "setuptools<66" wheel
    $PIP install -q -e $TP/calvin/calvin_env/tacto
    $PIP install -q -e $TP/calvin/calvin_env
    $PIP install -q --timeout 180 $TORCH
    $PIP install -q "pytorch-lightning==1.8.6" lightning_lite termcolor tqdm opencv-python-headless "hydra-core==1.1.1" omegaconf gitpython
    $PIP install -q -e $TP/calvin/calvin_models --no-deps
    $PIP install -q "transformers==4.46.3" safetensors zstandard scikit-image psutil gym
    $PIP install -q "numpy<1.24"          # CALVIN/tacto use the removed np.int alias
    ;;
  rlbench)
    $MM create -y -n rlbench -c conda-forge python=3.8 pip >/dev/null
    PIP="$MAMBA_ROOT_PREFIX/envs/rlbench/bin/python -m pip"
    export COPPELIASIM_ROOT=$TP/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
    export LD_LIBRARY_PATH=$COPPELIASIM_ROOT:$LD_LIBRARY_PATH QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
    (cd $TP/PyRep && $PIP install -q -r requirements.txt && $PIP install -q .)
    $PIP install -q -r $TP/RLBench_peract/requirements.txt   # natsort, pyquaternion, ... (as scripts/setup_rlbench_peract.sh)
    $PIP install -q -e $TP/RLBench_peract    # editable: the fork's setup.py omits rlbench.action_modes
    $PIP install -q --timeout 180 $TORCH
    $PIP install -q "transformers==4.46.3" safetensors scipy pyyaml zstandard psutil
    ;;
  alfred)
    $MM create -y -n alfred -c conda-forge python=3.8 pip >/dev/null
    PIP="$MAMBA_ROOT_PREFIX/envs/alfred/bin/python -m pip"
    $PIP install -q ai2thor==2.1.0 "flask==2.0.3" "Werkzeug==2.0.3" numpy pillow opencv-python-headless networkx
    $PIP install -q --timeout 180 $TORCH
    $PIP install -q "transformers==4.46.3" safetensors scipy pyyaml zstandard psutil
    ;;
  *) echo "unknown env $ENV"; exit 2 ;;
esac
echo "built env $ENV"
