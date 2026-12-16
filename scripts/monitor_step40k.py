import time
import subprocess
import sys

print("Monitoring train_alfred_executor_s0 to Step 40,000 completion...")
for attempt in range(12):
    time.sleep(15)
    res = subprocess.run([sys.executable, "scripts/query_colab.py", "tail"], capture_output=True, text=True)
    out = res.stdout
    print(f"\n--- Check {attempt+1} (elapsed {15*(attempt+1)}s) ---")
    for line in out.splitlines():
        if "step" in line or "EXECUTOR" in line or "FLAT" in line:
            print(line)
    if "40000" in out or "train.complete" in out:
        print("\nStep 40,000 reached or near completion!")
        break
