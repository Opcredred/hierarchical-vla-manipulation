#!/usr/bin/env bash
# Free space inside the WSL disk by deleting DOWNLOAD CACHES only (installed envs are untouched):
# pip's wheel cache and micromamba's package tarball cache.
du -sh ~/.cache/pip ~/mamba/pkgs 2>/dev/null
rm -rf ~/.cache/pip
export MAMBA_ROOT_PREFIX=~/mamba
~/micromamba-bin/bin/micromamba clean --all --yes >/dev/null 2>&1
df -h / | tail -1
du -sh ~/mamba/envs/* ~/.ai2thor 2>/dev/null
