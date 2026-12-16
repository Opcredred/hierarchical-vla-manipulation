#!/usr/bin/env bash
# Colab version of scripts/calvin_vec_eval.sh: NW processes x K envs (hvla/eval/calvin_vec_eval.py), then merge.
# Resumable: finished chains are skipped. Paths (--out, --executor, --planner) are relative to $HVLA_PROJECT.
source /content/repo/colab/vars.sh
cd $HVLA_PROJECT
NW=2; ARGS=(); PROTO=""; OUT=""; N=1000; AGENT="executor"; EXEC=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --nw) NW=$2; shift 2;;
    --protocol) PROTO=$2; ARGS+=("$1" "$2"); shift 2;;
    --agent) AGENT=$2; ARGS+=("$1" "$2"); shift 2;;
    --out) OUT=$2; ARGS+=("$1" "$2"); shift 2;;
    --num-chains) N=$2; ARGS+=("$1" "$2"); shift 2;;
    --executor) EXEC=$2; ARGS+=("$1" "$2"); shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done
mkdir -p $OUT
PIDS=()
for ((w=0; w<NW; w++)); do
  bash /content/repo/colab/env.sh calvin -m hvla.eval.calvin_vec_eval "${ARGS[@]}" --wid $w --nw $NW >> $OUT/worker$w.log 2>&1 &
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
bash /content/repo/colab/env.sh calvin -m hvla.eval.calvin_eval --merge --protocol $PROTO --agent "$AGENT" \
  --executor "$EXEC" --out $OUT --num-chains $N 2>&1 | grep -E "^\{|Error|Traceback"
