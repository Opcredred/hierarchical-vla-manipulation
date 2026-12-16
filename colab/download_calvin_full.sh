#!/usr/bin/env bash
# Decision D15: download a FULL CALVIN split zip into the Drive archive (task_D_D 177 GB, task_ABC_D 555 GB).
# Resumable (curl -C -); completion is verified against the server's Content-Length before writing <split>.zip.complete.
# Archive only: using the unlabelled play data in training is a separate methodology decision (not yet approved).
# Usage: bash colab/download_calvin_full.sh task_D_D
set -e
source /content/repo/colab/vars.sh
S=$1; D=$HVLA_PROJECT/archive/calvin_full; mkdir -p $D
URL=http://calvin.cs.uni-freiburg.de/dataset/$S.zip
WANT=$(curl -sI $URL | awk 'tolower($1)=="content-length:"{print $2}' | tr -d '\r')
for i in 1 2 3 4 5 6 7 8; do
  curl -sL --retry 20 --retry-delay 30 -C - -o $D/$S.zip $URL && break || { echo "attempt $i interrupted, resuming"; sleep 60; }
done
HAVE=$(stat -c %s $D/$S.zip)
if [ "$HAVE" = "$WANT" ]; then echo "{\"bytes\": $HAVE}" > $D/$S.zip.complete; echo "$S complete ($HAVE bytes)";
else echo "$S incomplete: $HAVE of $WANT bytes"; exit 1; fi
