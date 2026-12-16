#!/usr/bin/env bash
# RLBench feasibility setup (WSL, no sudo).
#  - CoppeliaSim EDU V4.1.0 (the version RLBench/PyRep require) -> D:\VLA-\third_party\CoppeliaSim
#  - micromamba env 'rlbench' (python 3.10 + gcc from conda-forge for PyRep's cffi build)
#  - PyRep + RLBench from GitHub
# Run: wsl -d Ubuntu -- bash /mnt/d/VLA-/feasibility/rlbench/setup_rlbench.sh
set -e
export MAMBA_ROOT_PREFIX=~/mamba
MM=~/micromamba-bin/bin/micromamba
ROOT=/mnt/d/VLA-; TP=$ROOT/third_party
mkdir -p $TP
CSIM=$TP/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04

[ -d ~/mamba/envs/rlbench ] || $MM create -y -n rlbench -c conda-forge python=3.10 pip git gcc gxx make >/dev/null
PY=~/mamba/envs/rlbench/bin/python; PIP="$PY -m pip"

if [ ! -d $CSIM ]; then
  cd $TP
  # server is slow and dropped an HTTP/2 stream once -> force HTTP/1.1, resume (-C -), retry
  for i in 1 2 3 4 5; do
    curl -L --http1.1 -C - --retry 5 -o csim.tar.xz https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz && break
  done
  $PY -c "import tarfile; tarfile.open('csim.tar.xz','r:xz').extractall('.')"
  rm csim.tar.xz
fi
export COPPELIASIM_ROOT=$CSIM
export LD_LIBRARY_PATH=$COPPELIASIM_ROOT:$LD_LIBRARY_PATH
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
# (checked AFTER adding CoppeliaSim dir: it bundles its own Qt5/lua libs)
echo "== CoppeliaSim shared-library dependencies that are NOT found on this system:"
ldd $CSIM/libcoppeliaSim.so | grep "not found" || echo "(none missing)"
ldd $CSIM/coppeliaSim | grep "not found" || echo "(none missing for binary)"
# conda-forge compilers are named x86_64-conda-linux-gnu-*; PyRep builds a cffi extension
export CC=~/mamba/envs/rlbench/bin/x86_64-conda-linux-gnu-gcc CXX=~/mamba/envs/rlbench/bin/x86_64-conda-linux-gnu-g++
$MM install -y -n rlbench -c conda-forge cffi >/dev/null
[ -d $TP/PyRep ] || ~/mamba/envs/rlbench/bin/git clone https://github.com/stepjam/PyRep.git $TP/PyRep
[ -d $TP/RLBench ] || ~/mamba/envs/rlbench/bin/git clone https://github.com/stepjam/RLBench.git $TP/RLBench
cd $TP/PyRep && echo "PyRep commit: $(~/mamba/envs/rlbench/bin/git rev-parse HEAD)"
$PIP install -q -r requirements.txt
$PIP install -q .
cd $TP/RLBench && echo "RLBench commit: $(~/mamba/envs/rlbench/bin/git rev-parse HEAD)"
$PIP install -q -r requirements.txt || true
$PIP install -q .
$PY -c "import pyrep, rlbench; print('pyrep + rlbench import OK')"
