#!/usr/bin/env bash
# Run hvla/eval/calvin_eval.py with NW parallel workers (each its own simulator + GPU model), then merge.
# All arguments are passed through; --nw N sets the worker count (default 2).
# Example: wsl -d Ubuntu -- bash /mnt/d/VLA-/scripts/calvin_eval.sh --protocol P1 --agent executor \
#            --executor runs/calvin/executor_D_s0/ckpt_last.pt --out results/calvin/P1_executor_D_s0 --nw 2
export HF_HOME=/mnt/d/VLA-/.hf_cache HF_HUB_OFFLINE=1
NW=2; ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ $1 == --nw ]]; then NW=$2; shift 2; else ARGS+=("$1"); shift; fi
done
OUT=""; for ((i=0; i<${#ARGS[@]}; i++)); do [[ ${ARGS[$i]} == --out ]] && OUT=${ARGS[$((i+1))]}; done
mkdir -p /mnt/d/VLA-/$OUT
for ((w=0; w<NW; w++)); do
  bash /mnt/d/VLA-/scripts/wsl_calvin_env.sh -m hvla.eval.calvin_eval "${ARGS[@]}" --wid $w --nw $NW \
    > /mnt/d/VLA-/$OUT/worker$w.log 2>&1 &
done
wait
bash /mnt/d/VLA-/scripts/wsl_calvin_env.sh -m hvla.eval.calvin_eval "${ARGS[@]}" --nw $NW --merge 2>&1 | grep -E "^\{|Error|Traceback"
