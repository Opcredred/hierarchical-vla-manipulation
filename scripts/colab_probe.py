import subprocess
import os

print("=== HOST & GPU INFO ===")
out = subprocess.getoutput("hostname; uptime; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader")
print(out)

print("\n=== RUNNING PROCESSES (matching python / calvin / alfred / bash / xvfb) ===")
out_ps = subprocess.getoutput("ps aux | grep -E 'python|calvin|alfred|thor|Xvfb' | grep -v 'grep' | awk '{print $1, $2, $3, $4, $9, $10, $11, $12, $13, $14, $15}'")
print(out_ps)

print("\n=== ORCHESTRATOR PROCESS ===")
out_orch = subprocess.getoutput("ps aux | grep orchestrator | grep -v 'grep'")
print(out_orch)
