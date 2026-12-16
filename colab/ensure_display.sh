#!/usr/bin/env bash
# Make sure the virtual X display :99 (needed by CoppeliaSim / AI2-THOR) is up. Xvfb is started in its OWN session
# (setsid): a notebook "Interrupt execution" signals everything started from the notebook, and it killed the
# previous Xvfb (Entry 39). Idempotent; used by setup.sh and by every job script that needs a display.
if ! xdpyinfo -display :99 >/dev/null 2>&1; then
  rm -f /tmp/.X99-lock /tmp/.X11-unix/X99
  setsid nohup Xvfb :99 -screen 0 1280x1024x24 >/dev/null 2>&1 < /dev/null &
  for i in 1 2 3 4 5 6 7 8 9 10; do xdpyinfo -display :99 >/dev/null 2>&1 && break; sleep 1; done
fi
xdpyinfo -display :99 >/dev/null 2>&1 && echo "Xvfb :99 running" || { echo "Xvfb :99 FAILED to start"; exit 1; }
