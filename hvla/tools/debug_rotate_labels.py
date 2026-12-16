"""Dev tool: why does the oracle miss completions of rotate/push windows under state restoration?

For a few failing rotate_* windows, prints per frame (relative to the window start): z-rotation
angle, displacement, and whether the block has non-robot contacts after restoring the state
(the rotate oracle requires end contacts other than the robot).
Run (WSL 'calvin'): bash scripts/wsl_calvin_env.sh -m hvla.tools.debug_rotate_labels
"""
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

from hvla.calvin import sim
from hvla.calvin.labels import restore
from hvla.data.calvin_shards import CalvinShardIndex

L = np.load("/mnt/d/VLA-/data/calvin/labels/task_D_D_training_labels.npz")
meta = "/mnt/d/VLA-/data/calvin/fetch_state/meta/task_D_D/training"
env = sim.make_env(meta, use_egl=False)
idx = CalvinShardIndex("/mnt/e/VLA-DATASET/calvin/task_D_D/training")
bad = [i for i in range(len(L["task"])) if str(L["task"][i]).startswith("rotate") and L["completion"][i] < 0][:3]
for w in bad:
    s, e, task = int(L["start"][w]), int(L["end"][w]), str(L["task"][w])
    obj = "block_" + task.split("_")[1]
    win = idx.get_window(s, e, keys=["robot_obs", "scene_obs"])
    i0 = restore(env, win["robot_obs"][0], win["scene_obs"][0])
    o0 = i0["scene_info"]["movable_objects"][obj]
    q0 = R.from_quat(o0["current_orn"])
    ruid = i0["robot_info"]["uid"]
    print(f"== window {w} {task} frames {s}-{e} ann={L['ann'][w]!r}; start contacts(non-robot)="
          f"{len([c for c in o0['contacts'] if c[2] != ruid])}")
    for f in range(e - 20, e + 1, 2):
        inf = restore(env, win["robot_obs"][f - s], win["scene_obs"][f - s])
        o = inf["scene_info"]["movable_objects"][obj]
        x, y, z = (R.from_quat(o["current_orn"]) * q0.inv()).as_euler("xyz", degrees=True)
        d = np.linalg.norm(np.array(o["current_pos"]) - np.array(o0["current_pos"]))
        nonrobot = len([c for c in o["contacts"] if c[2] != ruid])
        euler_raw = win["scene_obs"][f - s][9:12] if obj == "block_red" else None
        print(f"   f={f} rot z={z:7.1f} x={x:6.1f} y={y:6.1f} move={d:.3f} nonrobot_contacts={nonrobot} "
              f"pos_z={o['current_pos'][2]:.4f}")
os._exit(0)
