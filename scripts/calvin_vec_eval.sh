#!/usr/bin/env bash
# Resumable CALVIN evaluation: NW processes x K envs (hvla/eval/calvin_vec_eval.py), then merge -> summary.json.
# Re-running the same command resumes: finished chains (in chains.w*.jsonl) are skipped.
# Usage: bash scripts/calvin_vec_eval.sh --protocol P1 --agent executor --executor <ckpt> --out <dir> \
#          [--planner <ckpt>] [--train-split task_D_D] [--num-chains 1000] [--chain-set official] [--nw 3] [--k 4]
export HF_HOME=/mnt/d/VLA-/.hf_cache HF_HUB_OFFLINE=1
NW=3; ARGS=(); PROTO=""; OUT=""; N=1000; AGENT=""; EXEC=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --nw) NW=$2; shift 2;;
    --protocol) PROTO=$2; ARGS+=("$1" "$2"); shift 2;;
    --out) OUT=$2; ARGS+=("$1" "$2"); shift 2;;
    --num-chains) N=$2; ARGS+=("$1" "$2"); shift 2;;
    --agent) AGENT=$2; ARGS+=("$1" "$2"); shift 2;;
    --executor) EXEC=$2; ARGS+=("$1" "$2"); shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done
mkdir -p /mnt/d/VLA-/$OUT
PIDS=()
for ((w=0; w<NW; w++)); do
  bash /mnt/d/VLA-/scripts/wsl_calvin_env.sh -m hvla.eval.calvin_vec_eval "${ARGS[@]}" --wid $w --nw $NW \
    >> /mnt/d/VLA-/$OUT/worker$w.log 2>&1 &
  PIDS+=($!)
done
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
if [[ $FAIL -ne 0 ]]; then
  echo "Error: One or more CALVIN evaluation workers failed. Aborting merge." >&2
  exit 1
fi
bash /mnt/d/VLA-/scripts/wsl_calvin_env.sh -m hvla.eval.calvin_eval --merge --protocol $PROTO --agent "${AGENT:-executor}" \
  --executor "$EXEC" --out $OUT --num-chains $N 2>&1 | grep -E "^\{|Error|Traceback"
