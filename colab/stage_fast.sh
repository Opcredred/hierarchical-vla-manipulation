#!/usr/bin/env bash
# Copy data that training reads with random access from Google Drive to the session's local SSD (the Drive mount
# is too slow for that). Only COMPLETE fetches are staged; a `.staged` marker is the orchestrator's "done"
# artefact for the stage_calvin_<split> job (hvla/orchestrate/jobs.py). Safe to re-run.
# Files are copied with 16 parallel readers: the Drive mount serves one file at a time at ~10 MB/s (Entry 30).
source /content/repo/colab/vars.sh
for S in ${1:-task_D_D task_ABC_D}; do     # optional arg: one split
  SRC=$HVLA_PROJECT/archive/calvin/$S
  DST=$HVLA_FAST/data/calvin/shards/$S
  if [ -f $DST/.staged ]; then echo "CALVIN $S already staged"; continue; fi
  if [ -f $HVLA_PROJECT/data/calvin/fetch_state/$S.complete ] && [ -d $SRC/training ]; then
    mkdir -p $DST
    # copy every file whose (size, path) is not yet identical on the local side (also repairs partial copies)
    (cd $SRC && find training validation -type f -printf '%s %p\n' | sort) > /tmp/stage_src_$S.lst
    (cd $DST && find training validation -type f -printf '%s %p\n' 2>/dev/null | sort) > /tmp/stage_dst_$S.lst
    (cd $SRC && comm -23 /tmp/stage_src_$S.lst /tmp/stage_dst_$S.lst | cut -d' ' -f2- | xargs -P 16 -I{} cp --parents {} $DST/)
    (cd $DST && find training validation -type f -printf '%s %p\n' | sort) > /tmp/stage_dst_$S.lst
    missing=$(comm -23 /tmp/stage_src_$S.lst /tmp/stage_dst_$S.lst | wc -l)
    if [ "$missing" = "0" ]; then touch $DST/.staged; echo "staged CALVIN $S: $(wc -l < /tmp/stage_src_$S.lst) files, sizes verified";
    else echo "CALVIN $S staging incomplete: $missing files missing or wrong size"; fi
  else
    echo "CALVIN $S: fetch not complete on Drive yet; not staging"
  fi
done
if [ -d $HVLA_PROJECT/data/rlbench/store ]; then
  mkdir -p $HVLA_FAST/data/rlbench && rsync -a $HVLA_PROJECT/data/rlbench/store $HVLA_FAST/data/rlbench/ && echo "staged RLBench store"
fi
df -h /content | tail -1
