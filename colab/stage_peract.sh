#!/usr/bin/env bash
# Unpack one PerAct-18 split onto the session's local SSD ($HVLA_FAST/rlbench/peract/<split>), where RLBench prep and
# evaluation read it. Each task zip comes from Hugging Face via xet (~100+ MB/s); the CRC-checked copy on Drive
# (<archive>/rlbench/peract_zips/<split>/<task>.zip) is the fallback (the Drive mount reads one file at ~10 MB/s).
# Per-task markers make it resumable.   Usage: bash colab/stage_peract.sh <train|test>
set -e
source /content/repo/colab/vars.sh
S=$1; D=$HVLA_FAST/rlbench/peract/$S; Z=/content/_stage_zips
mkdir -p $D $Z
TASKS=$(python3 -c "from hvla.orchestrate.jobs import PERACT_TASKS; print(' '.join(PERACT_TASKS))")
n=0
for t in $TASKS; do
  [ -f $D/.$t.unpacked ] && continue
  zp=$(HF_HUB_OFFLINE=0 python3 -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download('hqfang/rlbench-18-tasks', 'data/$S/$t.zip', repo_type='dataset', local_dir='$Z'))" 2>/dev/null | tail -1) || zp=""
  if [ ! -f "$zp" ]; then zp=$Z/$t.zip; cp $HVLA_PROJECT/archive/rlbench/peract_zips/$S/$t.zip $zp; fi
  unzip -q -o "$zp" -d $D && rm -f "$zp" && touch $D/.$t.unpacked; n=$((n+1))
done
echo "PerAct $S: $(ls -a $D | grep -c '\.unpacked$') tasks unpacked ($n this run) -> $D"
