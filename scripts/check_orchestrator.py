import json
from pathlib import Path

state_file = Path("G:/My Drive/VLA-project/runs/orchestrator/state_gpu-cpu-prep-net.json")
with open(state_file, "r", encoding="utf-8") as f:
    jobs = json.load(f)

print("=== ALL PENDING ALFRED JOBS & DEPENDENCIES ===")
for k, v in jobs.items():
    if "alfred" in k and v.get("status") != "done":
        deps = v.get("deps", [])
        status = v.get("status")
        res = v.get("resource")
        print(f"{k} [{status}] ({res}): deps={deps}")
