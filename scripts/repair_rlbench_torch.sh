#!/usr/bin/env bash
# Repair after the disk-full incident (Entry 23): force-reinstall torch/torchvision/transformers in rlbench_peract
# (a truncated shared library made `import torch` die with SIGBUS).
PY=~/mamba/envs/rlbench_peract/bin/python
$PY -m pip install -q --no-cache-dir --force-reinstall --no-deps torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
$PY -m pip install -q --no-cache-dir --force-reinstall --no-deps "transformers==4.46.3" safetensors tokenizers
$PY -m pip install -q --no-cache-dir scipy pyyaml zstandard "nvidia-cudnn-cu12" 2>/dev/null
$PY -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
