import os
import json
import time
from datetime import datetime

STATE_PATH = r"G:\My Drive\VLA-project\runs\orchestrator\state_gpu-cpu-prep-net.json"
LOG_PATH = r"G:\My Drive\VLA-project\runs\orchestrator\orchestrator.log"
LOGS_DIR = r"G:\My Drive\VLA-project\runs\orchestrator\logs"

def check_status():
    if not os.path.exists(STATE_PATH):
        print(f"State file not found at {STATE_PATH}")
        return

    with open(STATE_PATH, "r", encoding="utf-8") as f:
        state = json.load(f)

    running = []
    done = []
    failed = []
    pending = []

    for k, v in state.items():
        if isinstance(v, dict):
            st = v.get("status")
            if st == "running":
                running.append((k, v))
            elif st in ("complete", "done"):
                done.append((k, v))
            elif st == "failed":
                failed.append((k, v))
            elif st == "pending":
                pending.append((k, v))

    print(f"=== ORCHESTRATOR STATUS: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")
    print(f"Total jobs: {len(state)} | Done: {len(done)} | Running: {len(running)} | Pending: {len(pending)} | Failed: {len(failed)}")

    print("\n--- RUNNING JOBS ---")
    for k, v in running:
        started = v.get("started", 0)
        dur = (time.time() - started) / 60.0 if started else 0
        res = v.get("resource", "unk")
        pid = v.get("pid", "unk")
        print(f"  [{res:4s}] {k} (PID {pid}, running ~{dur:.1f}m)")

    if failed:
        print("\n--- FAILED JOBS ---")
        for k, v in failed:
            print(f"  {k} (attempts={v.get('attempts')})")

    print("\n--- LATEST 12 ORCHESTRATOR LOG EVENTS ---")
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        print("".join(lines[-12:]))

    print("\n--- ACTIVE LOG TAILS ---")
    for k, _ in running:
        lp = os.path.join(LOGS_DIR, f"{k}.log")
        if os.path.exists(lp):
            with open(lp, "r", encoding="utf-8", errors="ignore") as f:
                ll = f.readlines()
            last_line = ll[-1].strip() if ll else "EMPTY"
            print(f"  [{k}] (total {len(ll)} lines): {last_line[:120]}")
        else:
            print(f"  [{k}] log not created yet")

if __name__ == "__main__":
    check_status()
