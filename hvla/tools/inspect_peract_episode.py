"""Dev tool: inspect one PerAct RLBench episode (pickled RLBench Observations need the fork installed).
Run (WSL env rlbench_peract): python -m hvla.tools.inspect_peract_episode <episode_dir>"""
import os, pickle, sys
import numpy as np
d = sys.argv[1]
demo = pickle.load(open(os.path.join(d, "low_dim_obs.pkl"), "rb"))
desc = pickle.load(open(os.path.join(d, "variation_descriptions.pkl"), "rb"))
var = pickle.load(open(os.path.join(d, "variation_number.pkl"), "rb"))
print("steps:", len(demo), "| variation:", var, "| descriptions:", desc[:3])
o = demo[0]
for k, v in vars(o).items():
    a = np.asarray(v) if v is not None else None
    print(f"  {k:28s} {None if a is None else (a.dtype, a.shape)}")
grip = np.array([ob.gripper_open for ob in demo]); print("gripper_open changes at:", np.where(np.diff(grip) != 0)[0].tolist())
