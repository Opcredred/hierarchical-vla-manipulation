#!/usr/bin/env bash
# Installs micromamba (user-space conda, no sudo needed) into ~/micromamba-bin
# and a small "probe" env with GL diagnostic tools from conda-forge.
set -e
mkdir -p ~/micromamba-bin && cd ~/micromamba-bin
if [ ! -x ./bin/micromamba ]; then
  # system has no bzip2 binary (and no sudo to install it) -> extract with Python's tarfile
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest -o mm.tar.bz2
  python3 -c "import tarfile; tarfile.open('mm.tar.bz2','r:bz2').extract('bin/micromamba','.')"
  chmod +x bin/micromamba && rm mm.tar.bz2
fi
export MAMBA_ROOT_PREFIX=~/mamba
./bin/micromamba --version
# GL/Vulkan diagnostic tools (mesa-demos provides glxinfo/eglinfo; vulkan-tools provides vulkaninfo)
./bin/micromamba create -y -n probe -c conda-forge python=3.10 mesa-demos vulkan-tools xorg-xvfb 2>&1 | tail -5 || \
./bin/micromamba create -y -n probe -c conda-forge python=3.10 2>&1 | tail -3
./bin/micromamba env list
