import glob
import json
import os
from pathlib import Path

if os.path.exists("/content"):
    root = Path("/content/drive/MyDrive/VLA-project/results/alfred")
else:
    root = Path("G:/My Drive/VLA-project/results/alfred")

print("=== ALFRED LIVE EVALUATION METRICS ===")
for split in ["valid_seen", "valid_unseen"]:
    files = sorted(glob.glob(os.path.join(str(root), split, "flat_g_s0", "episodes*.jsonl")))
    recs = []
    for f in files:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except Exception:
                    pass
    if not recs:
        print(f"[{split}] No episodes yet.")
        continue
    n = len(recs)
    succ = sum(1 for r in recs if r.get("success"))
    sr = succ / n * 100
    gc = sum(r.get("goal_condition_success", 0) for r in recs) / n * 100
    stop_reasons = {}
    for r in recs:
        sr_name = r.get("stop_reason", "unknown")
        stop_reasons[sr_name] = stop_reasons.get(sr_name, 0) + 1
    
    print(f"[{split}] Total: {n} episodes | Success: {succ}/{n} ({sr:.2f}%) | Mean Goal Condition: {gc:.2f}%")
    print(f"   Stop Reasons: {stop_reasons}")
    if succ > 0:
        for r in recs:
            if r.get("success"):
                print(f"   SUCCESS DETAILS: Type='{r.get('type')}', Goal='{r.get('goal_instr')}', Steps={r.get('steps')}, Time={r.get('seconds')}s")
