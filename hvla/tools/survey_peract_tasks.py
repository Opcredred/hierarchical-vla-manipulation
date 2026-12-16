"""Dev tool: survey the structure of PerAct RLBench-18 demos to design sub-goal breakdowns.
Per task (test split, first 5 episodes): steps, gripper-change count, PerAct-style keyframe count,
and example variation descriptions. Also prints camera parameter keys available in obs.misc.
Run (WSL rlbench_peract): bash scripts/wsl_rlbench_env.sh -m hvla.tools.survey_peract_tasks
"""
import glob
import os
import pickle

import numpy as np

from hvla.rlbench.keyframes import keypoint_discovery

ROOT = "/mnt/e/VLA-DATASET/rlbench/peract/test"
for task in sorted(os.listdir(ROOT)):
    eps = sorted(glob.glob(f"{ROOT}/{task}/all_variations/episodes/episode*"), key=lambda p: int(p.split("episode")[-1]))[:5]
    rows = []
    for e in eps:
        demo = pickle.load(open(f"{e}/low_dim_obs.pkl", "rb"))
        desc = pickle.load(open(f"{e}/variation_descriptions.pkl", "rb"))
        g = np.array([o.gripper_open for o in demo])
        rows.append((len(demo), int((np.diff(g) != 0).sum()), len(keypoint_discovery(demo)), desc[0]))
    print(f"{task:30s} steps {[r[0] for r in rows]} grip-changes {[r[1] for r in rows]} keyframes {[r[2] for r in rows]}")
    print(f"{'':30s} e.g. {[r[3] for r in rows[:3]]}")
misc = pickle.load(open(glob.glob(f"{ROOT}/open_drawer/all_variations/episodes/episode0/low_dim_obs.pkl")[0], "rb"))[0].misc
print("obs.misc keys:", sorted(misc.keys()))
