import glob
import json
import os

path = "/content/drive/MyDrive/VLA-project/results/alfred/valid_seen/flat_g_s0/episodes*.jsonl"
for f in glob.glob(path):
    for l in open(f):
        r = json.loads(l)
        if r.get("success"):
            print("FOUND SUCCESS:")
            print("Trial:", r.get("trial"))
            print("Type:", r.get("type"))
            print("Goal:", r.get("goal_instr"))
            print("Steps:", r.get("steps"))
            print("GC:", r.get("goal_condition_success"))
            print("Stop Reason:", r.get("stop_reason"))
