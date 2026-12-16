#!/usr/bin/env bash
# Retry the torch install in rlbench_peract with a long timeout (download-r2.pytorch.org timed out once).
PY=~/mamba/envs/rlbench_peract/bin/python
for i in 1 2 3; do
  $PY -m pip install -q --no-cache-dir --timeout 180 --retries 10 torch==2.4.1 torchvision==0.19.1 \
      --index-url https://download.pytorch.org/whl/cu121 && break
  echo "attempt $i failed"; sleep 30
done
cd /tmp && $PY -c "import rlbench, torch, transformers; from rlbench.tasks import PlaceWineAtRackLocation; from rlbench.action_modes.action_mode import MoveArmThenGripper; print('rlbench_peract OK, torch', torch.__version__, torch.cuda.is_available(), 'transformers', transformers.__version__)"
