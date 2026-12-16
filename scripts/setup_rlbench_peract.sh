#!/usr/bin/env bash
# RLBench for all RLBench experiments = PerAct's fork (MohitShridhar/RLBench, branch 'peract').
# Why the fork: 3 of the PerAct-18 tasks (slide_block_to_color_target, sweep_to_dustpan_of_size,
# place_wine_at_rack_location) exist only there (approved A4), and the fork also contains every task of
# the multi-step subset, so one simulator version serves both. PerAct's README uses Python 3.8.
# Env 'rlbench_peract' (py3.8) + PyRep (same checkout/CoppeliaSim 4.1 as feasibility) + the fork.
# Run: wsl -d Ubuntu -- bash /mnt/d/VLA-/scripts/setup_rlbench_peract.sh
set -e
export MAMBA_ROOT_PREFIX=~/mamba
MM=~/micromamba-bin/bin/micromamba
TP=/mnt/d/VLA-/third_party
CSIM=$TP/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
[ -d ~/mamba/envs/rlbench_peract ] || $MM create -y -n rlbench_peract -c conda-forge python=3.8 pip git gcc gxx cffi libxkbcommon libxcb >/dev/null
PY=~/mamba/envs/rlbench_peract/bin/python; PIP="$PY -m pip"
export COPPELIASIM_ROOT=$CSIM LD_LIBRARY_PATH=$CSIM:$LD_LIBRARY_PATH QT_QPA_PLATFORM_PLUGIN_PATH=$CSIM
export CC=~/mamba/envs/rlbench_peract/bin/x86_64-conda-linux-gnu-gcc CXX=~/mamba/envs/rlbench_peract/bin/x86_64-conda-linux-gnu-g++
[ -d $TP/RLBench_peract ] || ~/mamba/envs/rlbench_peract/bin/git clone -q -b peract https://github.com/MohitShridhar/RLBench.git $TP/RLBench_peract
echo "RLBench(peract) commit: $(cd $TP/RLBench_peract && ~/mamba/envs/rlbench_peract/bin/git rev-parse HEAD)"
cd $TP/PyRep && $PIP install -q -r requirements.txt && $PIP install -q .
cd $TP/RLBench_peract && $PIP install -q -r requirements.txt && $PIP install -q .
cd /tmp && $PY -c "import pyrep, rlbench; from rlbench.tasks import PlaceWineAtRackLocation, SweepToDustpanOfSize, SlideBlockToColorTarget; print('pyrep + rlbench(peract) import OK, PerAct-only tasks importable')"
