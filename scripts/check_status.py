import json
from pathlib import Path

state_path = Path('G:/My Drive/VLA-project/runs/orchestrator/state_gpu-cpu-prep-net.json')
with open(state_path, 'r', encoding='utf-8') as f:
    jobs = json.load(f)

counts = {}
for name, info in jobs.items():
    st = info.get('status', 'unknown').lower()
    counts[st] = counts.get(st, 0) + 1

print(f"Total jobs registered: {len(jobs)}")
print("Status counts:", counts)

print("\n--- RUNNING JOBS ---")
for name, info in jobs.items():
    if info.get('status', '').lower() == 'running':
        print(f"  * {name}: PID={info.get('pid')}, slot={info.get('slot')}, started={info.get('started_at')}")

print("\n--- RECENTLY ENDED JOBS ---")
ended = [
    (name, info) for name, info in jobs.items() 
    if info.get('status', '').lower() in ('done', 'failed') and info.get('ended_at')
]
ended.sort(key=lambda x: str(x[1].get('ended_at', '')), reverse=True)
for name, info in ended[:10]:
    print(f"  * {name}: status={info.get('status')}, rc={info.get('returncode')}, ended={info.get('ended_at')}")

print("\n--- PENDING JOBS ---")
pending = [name for name, info in jobs.items() if info.get('status', '').lower() == 'pending']
print(f"Count pending: {len(pending)}")
for name in pending[:15]:
    print(f"  . {name}")
if len(pending) > 15:
    print(f"  ... and {len(pending) - 15} more")
