#!/usr/bin/env bash
# Model-inference dependencies inside the RLBench eval env (rlbench_peract, py3.8): torch 2.4.1+cu121
# (last py3.8 release), transformers 4.46.3 (last py3.8 release), scipy, pyyaml, zstandard.
# --no-cache-dir: pip caches filled the C: drive once (RESEARCH_LOG Entry 23).
PY=~/mamba/envs/rlbench_peract/bin/python
$PY -m pip install -q --no-cache-dir torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
$PY -m pip install -q --no-cache-dir "transformers==4.46.3" safetensors scipy pyyaml zstandard
$PY -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
