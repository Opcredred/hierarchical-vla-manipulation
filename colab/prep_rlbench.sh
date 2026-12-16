#!/usr/bin/env bash
# RLBench keyframe prep on Colab, one task at a time (resumable via the build's manifest):
#   fetch <task>.zip -> unzip to the local SSD -> hvla.rlbench.build_dataset --tasks <task> (output on Drive)
#   -> train split only: delete the unpacked episodes (test episodes stay; RLBench evaluation replays them).
# The zip comes from Hugging Face via xet (~100-170 MB/s); reading one large file from the Drive mount runs at ~10 MB/s
# (Entry 30). The CRC-checked copy on Drive (archive/rlbench/peract_zips) is the fallback.
# Usage: bash colab/prep_rlbench.sh <train|test>
set -e
source /content/repo/colab/vars.sh
S=$1
D=$HVLA_FAST/rlbench/peract/$S; Z=/content/_prep_zips; mkdir -p $D $Z
TASKS=$(python3 -c "from hvla.orchestrate.jobs import PERACT_TASKS; print(' '.join(PERACT_TASKS))")
built() {  # task already in the manifest and its output file exists?
  python3 -c "
import json, os, sys
from hvla import paths
d = os.path.join(paths.RLBENCH_KEYFRAMES, '$S'); m = os.path.join(d, 'manifest.json')
sys.exit(0 if os.path.exists(m) and '$1' in json.load(open(m)) and os.path.exists(os.path.join(d, '$1.pkl.gz')) else 1)"
}
for t in $TASKS; do
  if built $t; then echo "$S/$t: already built"; continue; fi
  if [ ! -f $D/.$t.unpacked ]; then
    zp=$(HF_HUB_OFFLINE=0 python3 -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download('hqfang/rlbench-18-tasks', 'data/$S/$t.zip', repo_type='dataset', local_dir='$Z'))" 2>/dev/null | tail -1) || zp=""
    if [ ! -f "$zp" ]; then
      echo "$S/$t: HF fetch failed, copying from Drive"; zp=$Z/$t.zip; cp $HVLA_PROJECT/archive/rlbench/peract_zips/$S/$t.zip $zp
    fi
    unzip -q -o "$zp" -d $D && rm -f "$zp" && touch $D/.$t.unpacked
  fi
  bash /content/repo/colab/env.sh rlbench -m hvla.rlbench.build_dataset --split $S --tasks $t
  if [ "$S" = "train" ]; then rm -rf $D/$t $D/.$t.unpacked; fi
done
echo "RLBench $S prep finished"
