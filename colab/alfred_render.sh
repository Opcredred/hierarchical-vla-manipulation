#!/usr/bin/env bash
# Re-render ALFRED expert trajectories on Colab (decision A6; hvla/alfred/render.py) with NW parallel AI2-THOR 2.1.0
# players on Xvfb :99, straight into Drive (<archive>/alfred/renders/<split>). Resumable. Ends with --finalize, which
# writes renders/<split>.complete (the orchestrator's done artefact) once every trajectory is rendered or recorded
# as failed; exit 1 otherwise (the orchestrator retries).
# A single warm-up player starts first: it downloads the THOR 2.1.0 build once (parallel first starts would race)
# and fails fast if the display does not work.
# Usage: bash colab/alfred_render.sh <split> [nw]
source /content/repo/colab/vars.sh
bash /content/repo/colab/ensure_display.sh || exit 1
cd $HVLA_PROJECT
SPLIT=${1:-train}; NW=${2:-3}
bash /content/repo/colab/env.sh alfred -c "from hvla.alfred.common import make_env; e = make_env(); \
import numpy as np; print('THOR warm-up ok, frame mean', float(np.asarray(e.last_event.frame).mean())); e.stop()" || exit 1
mkdir -p runs/alfred/render_logs
for ((w=0; w<NW; w++)); do
  bash /content/repo/colab/env.sh alfred -m hvla.alfred.render --split $SPLIT --wid $w --nw $NW \
    >> runs/alfred/render_logs/${SPLIT}_w$w.log 2>&1 &
  sleep 20
done
wait
bash /content/repo/colab/env.sh alfred -m hvla.alfred.render --split $SPLIT --finalize
