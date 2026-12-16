#!/usr/bin/env bash
# CALVIN feasibility setup (WSL, no sudo).
#  - micromamba env 'calvin' (python 3.8, as in the official CALVIN README)
#  - official repo + calvin_env (PyBullet simulator) in D:\VLA-\third_party\calvin
#  - debug split (1.3 GB) in D:\VLA-\data\calvin\calvin_debug_dataset
# Run: wsl -d Ubuntu -- bash /mnt/d/VLA-/feasibility/calvin/setup_calvin.sh
set -e
export MAMBA_ROOT_PREFIX=~/mamba
MM=~/micromamba-bin/bin/micromamba
ROOT=/mnt/d/VLA-
TP=$ROOT/third_party; DATA=$ROOT/data/calvin
mkdir -p $TP $DATA

[ -d ~/mamba/envs/calvin ] || $MM create -y -n calvin -c conda-forge python=3.8 pip git cmake >/dev/null
PY=~/mamba/envs/calvin/bin/python; PIP="$PY -m pip"

if [ ! -d $TP/calvin ]; then
  ~/mamba/envs/calvin/bin/git clone --recurse-submodules https://github.com/mees/calvin.git $TP/calvin
fi
cd $TP/calvin
echo "calvin commit: $(~/mamba/envs/calvin/bin/git rev-parse HEAD)"
$PIP install -q "setuptools<66" wheel
$PIP install -q -e calvin_env/tacto
$PIP install -q -e calvin_env
# CALVIN/tacto code uses the np.int alias removed in numpy 1.24 -> pin (known CALVIN requirement)
$PIP install -q "numpy<1.24"
$PY -c "import pybullet, calvin_env; print('pybullet', pybullet.getAPIVersion(), 'calvin_env OK')"

if [ ! -d $DATA/calvin_debug_dataset ]; then
  cd $DATA
  curl -L -o calvin_debug_dataset.zip http://calvin.cs.uni-freiburg.de/dataset/calvin_debug_dataset.zip
  $PY -c "import zipfile; zipfile.ZipFile('calvin_debug_dataset.zip').extractall('.')"
  rm calvin_debug_dataset.zip
fi
ls $DATA/calvin_debug_dataset
du -sh $DATA/calvin_debug_dataset
