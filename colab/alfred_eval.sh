#!/usr/bin/env bash
# ALFRED closed-loop evaluation on Colab (hvla/eval/alfred_eval.py, official protocol): NW parallel AI2-THOR 2.1.0
# workers split the episodes of one split, then merge -> <out>/summary.json. Resumable.
# Paths (--out, --executor, --planner) are relative to $HVLA_PROJECT.
# Usage: bash colab/alfred_eval.sh --split valid_seen|valid_unseen --agent flat|hierarchical --executor <ckpt>
#        [--planner <ckpt>] --lang g|s --out <dir> [--nw 4]      (D19 language setting; default g)
source /content/repo/colab/vars.sh
bash /content/repo/colab/ensure_display.sh || exit 1
cd $HVLA_PROJECT
NW=4; ARGS=(); OUT=""; AGENT=""; SPLIT=""; LANG_SET=g
while [[ $# -gt 0 ]]; do
  case $1 in
    --nw) NW=$2; shift 2;;
    --out) OUT=$2; ARGS+=("$1" "$2"); shift 2;;
    --agent) AGENT=$2; ARGS+=("$1" "$2"); shift 2;;
    --split) SPLIT=$2; ARGS+=("$1" "$2"); shift 2;;
    --lang) LANG_SET=$2; ARGS+=("$1" "$2"); shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done
# one warm-up player first: downloads the THOR 2.1.0 build once and fails fast if the display does not work
bash /content/repo/colab/env.sh alfred -c "from hvla.alfred.common import make_env; e = make_env(); e.stop(); print('THOR warm-up ok')" || exit 1
mkdir -p $OUT
PIDS=()
for ((w=0; w<NW; w++)); do
  bash /content/repo/colab/env.sh alfred -m hvla.eval.alfred_eval "${ARGS[@]}" --wid $w --nw $NW >> $OUT/worker$w.log 2>&1 &
  PIDS+=($!)
  sleep 5
done
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
if [[ $FAIL -ne 0 ]]; then
  echo "Error: One or more ALFRED evaluation workers failed. Aborting merge." >&2
  exit 1
fi
bash /content/repo/colab/env.sh alfred -m hvla.eval.alfred_eval --merge --agent $AGENT --split $SPLIT --lang $LANG_SET --executor none --out $OUT \
  2>&1 | grep -E "^\{|Error|Traceback"
