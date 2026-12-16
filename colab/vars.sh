#!/usr/bin/env bash
# Environment variables for every Colab process (sourced by setup.sh, env.sh and the notebook).
export HVLA_PROJECT=/content/drive/MyDrive/VLA-project      # persistent (Google Drive)
export HVLA_FAST=/content/fast                              # local SSD hot copies (per session)
export HVLA_THIRD_PARTY=/content/third_party                # upstream repos + simulators (per session)
export HF_HOME=/content/hf_cache                            # pretrained weights (downloaded once per session)
export MAMBA_ROOT_PREFIX=/root/mamba
export PYTHONPATH=/content/repo${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1
export HVLA_LOGS=$HVLA_PROJECT/runs/colab_logs              # readable from the laptop via G:\My Drive
# GPU EGL for CALVIN only on GPU runtimes
if nvidia-smi >/dev/null 2>&1; then export HVLA_EGL=1; else export HVLA_EGL=0; fi
