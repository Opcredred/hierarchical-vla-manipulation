# KEEP-ALIVE / AUTO-RELEASE for an unattended Colab session (docs/HANDOFF.md §9).
# Paste into a notebook cell (or `exec(open('/content/repo/colab/keepalive.py').read())`), run it, leave the tab open.
# - Prints a one-line status every 10 min, so Colab sees the session as active.
# - When the orchestrator's python process has exited (all queued jobs done, or it crashed), it releases the runtime
#   (google.colab.runtime.unassign), so compute units stop being used. Everything is on Drive; a new session resumes via
#   setup.sh + orchestrator (docs/HANDOFF.md §3).
# - BEFORE a new Claude session drives the notebook: Runtime > Interrupt execution (stops only this cell).
import json
import os
import time

import psutil
from google.colab import runtime

P = '/content/drive/MyDrive/VLA-project'


def orchestrator_alive():
    """Only the orchestrator's python process (its bash -c launcher can linger and must not count)."""
    me = os.getpid()
    for p in psutil.process_iter(['pid', 'cmdline']):
        c = p.info['cmdline'] or []
        if p.info['pid'] != me and c and 'python' in os.path.basename(c[0]) and 'hvla.orchestrate.run' in ' '.join(c):
            return True
    return False


while True:
    try:
        import glob
        files = glob.glob(f'{P}/runs/orchestrator/state_*.json')
        st = {}
        for f in sorted(files):
            try:
                st.update(json.load(open(f)))
            except Exception:
                pass
        n = {s: sum(1 for v in st.values() if isinstance(v, dict) and v.get('status') == s)
             for s in ('done', 'running', 'pending', 'failed', 'blocked')}
        running = [k for k, v in st.items() if isinstance(v, dict) and v.get('status') == 'running']
    except Exception as e:  # noqa: BLE001
        n, running = str(e), []
    alive = orchestrator_alive()
    print(time.strftime('%Y-%m-%d %H:%M UTC'), '| orchestrator', 'alive' if alive else 'EXITED', '|', n, '|', running, flush=True)
    if not alive:
        print('orchestrator finished -> releasing the runtime (stops CU usage)', flush=True)
        time.sleep(5)
        runtime.unassign()
        break
    time.sleep(600)
