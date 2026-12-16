#!/usr/bin/env bash
# Makes the OFFICIAL CALVIN evaluation code importable in the WSL env 'calvin' (py3.8), so our
# harness calls calvin_agent.evaluation.* directly instead of re-implementing it:
#   - get_sequences(1000)                      -> the official 1000 evaluation chains
#   - get_env_state_for_initial_condition()    -> seeded with pyhash.fnv1_32 (exactness matters)
#   - task oracle + new_playtable_validation.yaml annotations
# Installs: torch 2.4.1+cu121 (last release supporting py3.8; has sm_89 kernels for the RTX 4050),
# calvin_models (editable, --no-deps) and the light deps its evaluation modules import.
# Run: wsl -d Ubuntu -- bash /mnt/d/VLA-/scripts/setup_calvin_eval_env.sh
set -e
export MAMBA_ROOT_PREFIX=~/mamba
MM=~/micromamba-bin/bin/micromamba
PY=~/mamba/envs/calvin/bin/python; PIP="$PY -m pip"
$PIP install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
# pyhash (used by CALVIN to seed each chain's initial state) does not compile from the PyPI sdist
# with current compilers (pybind11 header errors); conda-forge ships a prebuilt py3.8 build of the
# same library, which keeps the official seeding exact.
$MM install -y -n calvin -c conda-forge pyhash >/dev/null 2>&1
$PIP install -q "setuptools<66"
$PIP install -q "pytorch-lightning==1.8.6" lightning_lite termcolor tqdm opencv-python-headless "hydra-core==1.1.1" omegaconf gitpython
$PIP install -q -e /mnt/d/VLA-/third_party/calvin/calvin_models --no-deps
$PIP install -q "numpy<1.24"   # keep the CALVIN numpy pin (np.int alias)
cd /tmp
$PY - <<'EOF'
import torch, pyhash
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
from calvin_agent.evaluation.multistep_sequences import get_sequences
from calvin_agent.evaluation.utils import get_env_state_for_initial_condition
from calvin_agent.evaluation import evaluate_policy
seqs = get_sequences(1000)
print("official eval sequences:", len(seqs), "first:", seqs[0])
r, s = get_env_state_for_initial_condition(seqs[0][0])
print("initial scene_obs[:6]:", s[:6].round(3).tolist())
EOF
