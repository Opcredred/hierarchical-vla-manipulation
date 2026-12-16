#!/usr/bin/env bash
# Provide the X11/xcb libs CoppeliaSim's Qt xcb plugin needs but the system lacks, without sudo:
# install conda-forge libxkbcommon + libxcb into the rlbench env and copy ONLY the missing
# libs into ~/rlbench_syslibs (keeps conda's other libs away from CoppeliaSim's bundled Qt).
export MAMBA_ROOT_PREFIX=~/mamba
~/micromamba-bin/bin/micromamba install -y -n rlbench -c conda-forge libxkbcommon libxcb >/dev/null 2>&1
mkdir -p ~/rlbench_syslibs
C=/mnt/d/VLA-/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
for i in 1 2 3 4 5; do
  missing=$(LD_LIBRARY_PATH=$C:$HOME/rlbench_syslibs:/usr/lib/wsl/lib ldd $C/platforms/libqxcb.so | awk '/not found/{print $1}')
  [ -z "$missing" ] && break
  for m in $missing; do
    if [ -e ~/mamba/envs/rlbench/lib/$m ]; then cp -L ~/mamba/envs/rlbench/lib/$m ~/rlbench_syslibs/ && echo "copied $m"; else echo "NOT AVAILABLE in conda env: $m"; fi
  done
done
echo "== remaining missing:"; LD_LIBRARY_PATH=$C:$HOME/rlbench_syslibs:/usr/lib/wsl/lib ldd $C/platforms/libqxcb.so | grep "not found" || echo "(none)"
