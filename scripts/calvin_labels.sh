#!/usr/bin/env bash
# Compute oracle completion frames + symbolic states for all annotated windows of a CALVIN
# split/part (hvla/calvin/labels.py), with N parallel simulator workers, then merge.
# Usage: wsl -d Ubuntu -- bash /mnt/d/VLA-/scripts/calvin_labels.sh task_D_D training 4
set -e
SPLIT=$1; PART=$2; NW=${3:-4}
LOG=/mnt/d/VLA-/data/calvin/labels/logs; mkdir -p $LOG
for ((i=0; i<NW; i++)); do
  bash /mnt/d/VLA-/scripts/wsl_calvin_env.sh -m hvla.calvin.labels --split $SPLIT --part $PART --wid $i --nw $NW \
    > $LOG/${SPLIT}_${PART}_w$i.log 2>&1 &
done
wait
grep -h "saved\|Traceback\|Error" $LOG/${SPLIT}_${PART}_w*.log
bash /mnt/d/VLA-/scripts/wsl_calvin_env.sh -m hvla.calvin.labels --split $SPLIT --part $PART --nw $NW --merge 2>&1 | grep -E "merged|Error|assert"
