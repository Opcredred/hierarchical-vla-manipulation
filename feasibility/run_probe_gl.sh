#!/usr/bin/env bash
# Creates the 'probe' micromamba env (python 3.10 + moderngl) and runs probe_gl.py
export MAMBA_ROOT_PREFIX=~/mamba
MM=~/micromamba-bin/bin/micromamba
[ -d ~/mamba/envs/probe ] || $MM create -y -n probe -c conda-forge python=3.10 pip >/dev/null
~/mamba/envs/probe/bin/pip install -q moderngl
~/mamba/envs/probe/bin/python /mnt/d/VLA-/feasibility/probe_gl.py
