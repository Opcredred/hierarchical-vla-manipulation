#!/usr/bin/env bash
# Run python inside one of the simulator envs on Colab (built by colab/build_env.sh).
# Usage: bash colab/env.sh <calvin|rlbench|alfred> <python args...>
# Equivalent of the laptop's scripts/wsl_{calvin,rlbench,alfred}_env.sh.
ENV=$1; shift
source /content/repo/colab/vars.sh
export HF_HUB_OFFLINE=1
case $ENV in
  calvin) ;;
  rlbench)
    export COPPELIASIM_ROOT=$HVLA_THIRD_PARTY/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
    export LD_LIBRARY_PATH=$COPPELIASIM_ROOT:$LD_LIBRARY_PATH QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT DISPLAY=:99 ;;
  alfred)
    if DISPLAY=:1 xdpyinfo >/dev/null 2>&1; then
      export DISPLAY=:1
    else
      export DISPLAY=:99
    fi
    export ALFRED_ROOT=$HVLA_THIRD_PARTY/alfred
    export PYTHONPATH=$PYTHONPATH:$ALFRED_ROOT:$ALFRED_ROOT/gen ;;

  *) echo "unknown env $ENV"; exit 2 ;;
esac
exec $MAMBA_ROOT_PREFIX/envs/$ENV/bin/python "$@"
