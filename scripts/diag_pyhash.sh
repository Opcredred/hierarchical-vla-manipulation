#!/usr/bin/env bash
# Diagnose pyhash installation options for the calvin env (py3.8)
export MAMBA_ROOT_PREFIX=~/mamba
MM=~/micromamba-bin/bin/micromamba
echo "== conda-forge pyhash builds:"; $MM search -c conda-forge "pyhash" 2>&1 | tail -8
PIP="$HOME/mamba/envs/calvin/bin/python -m pip"
echo "== pyhash versions on PyPI:"; $PIP index versions pyhash 2>/dev/null | head -3
cd /tmp && rm -rf pyhash_src && mkdir pyhash_src && cd pyhash_src
$PIP download --no-deps --no-binary :all: pyhash==0.9.3 -q -d . 2>&1 | tail -1
tar xzf pyhash-0.9.3.tar.gz && ls pyhash-0.9.3 pyhash-0.9.3/src | head -30
grep -rn "nargs" pyhash-0.9.3/src/pybind11/include/pybind11/attr.h | head -3
grep -rn "PyUnicode\|py::str\|unicode" pyhash-0.9.3/src/Hash.h pyhash-0.9.3/src/*.cpp 2>/dev/null | head -10
