import time
import subprocess
import sys

print("Monitoring train_alfred_flat_g_s0 and planner to Step 40,000 completion...")
sys.stdout.flush()

for attempt in range(25):
    time.sleep(25)
    print(f"\n=== Check {attempt+1} (elapsed {25*(attempt+1)}s) ===")
    
    # Query flat log
    res_flat = subprocess.run([sys.executable, "scripts/query_colab.py", "sh:tail -n 2 /content/drive/MyDrive/VLA-project/runs/orchestrator/logs/train_alfred_flat_g_s0.log"], capture_output=True, text=True)
    for l in res_flat.stdout.strip().splitlines():
        print("[FLAT]", l)
        
    # Query planner log
    res_plan = subprocess.run([sys.executable, "scripts/query_colab.py", "sh:tail -n 1 /content/drive/MyDrive/VLA-project/runs/orchestrator/logs/train_alfred_planner_g_s0.log"], capture_output=True, text=True)
    for l in res_plan.stdout.strip().splitlines():
        print("[PLANNER]", l)
        
    sys.stdout.flush()
    
    if "step\": 40000" in res_flat.stdout or "done: 40000 steps" in res_flat.stdout:
        print("\n>>> Flat Goal Baseline reached Step 40,000! Checking orchestrator...")
        time.sleep(5)
        res_orch = subprocess.run([sys.executable, "scripts/query_colab.py", "sh:tail -n 10 /content/orch_gpu.out"], capture_output=True, text=True)
        print(res_orch.stdout)
        break
