#!/usr/bin/env bash
# RLBench PerAct-18 closed-loop evaluation on Colab: unpack the test split locally if needed, run NW parallel
# CoppeliaSim workers (they split the 18 tasks), then merge -> <out>/summary.json. Resumable.
# Paths (--out, --executor, --planner) are relative to $HVLA_PROJECT.
# Usage: bash colab/rlbench_eval.sh --agent flat|hierarchical --executor <ckpt> [--planner <ckpt>] --out <dir> [--nw 6]
source /content/repo/colab/vars.sh
cd $HVLA_PROJECT
NW=6; ARGS=(); OUT=""; AGENT=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --nw) NW=$2; shift 2;;
    --out) OUT=$2; ARGS+=("$1" "$2"); shift 2;;
    --agent) AGENT=$2; ARGS+=("$1" "$2"); shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done
bash /content/repo/colab/ensure_display.sh || exit 1
flock /tmp/hvla_stage_peract_test.lock bash /content/repo/colab/stage_peract.sh test || exit 1
mkdir -p $OUT
PIDS=()
for ((w=0; w<NW; w++)); do
  bash /content/repo/colab/env.sh rlbench -m hvla.eval.rlbench_eval "${ARGS[@]}" --wid $w --nw $NW >> $OUT/worker$w.log 2>&1 &
  PIDS+=($!)
done
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
if [[ $FAIL -ne 0 ]]; then
  echo "Error: One or more evaluation workers failed. Aborting merge." >&2
  exit 1
fi
bash /content/repo/colab/env.sh rlbench -m hvla.eval.rlbench_eval --merge --agent $AGENT --executor none --out $OUT 2>&1 | grep -E "^\{|Error|Traceback"
