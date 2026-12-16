"""CALVIN feasibility smoke test (runs inside WSL, env 'calvin').

1. Instantiates the CALVIN PyBullet environment from the debug dataset's own hydra config
   (same mechanism as calvin_models/calvin_agent/evaluation/utils.py::get_env).
2. Resets to a recorded demo state, replays recorded actions and measures steps/s with
   EGL (GPU) rendering and with PyBullet's CPU TinyRenderer.
3. Runs the official task oracle (calvin_env/conf/tasks/new_playtable_tasks.yaml) on the
   replayed transition to confirm subtask success detection works.
4. Saves static/gripper camera frames to feasibility/calvin/smoke_frames.png.
Usage: python smoke_calvin.py [egl|noegl]
"""
import sys
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

ROOT = Path("/mnt/d/VLA-")
DATA = ROOT / "data/calvin/calvin_debug_dataset"
use_egl = (sys.argv[1] if len(sys.argv) > 1 else "egl") == "egl"

split = DATA / "validation"
cfg = OmegaConf.load(split / ".hydra" / "merged_config.yaml")
cfg.env.use_egl = use_egl
hydra.initialize(".")
t0 = time.time()
env = hydra.utils.instantiate(cfg.env, show_gui=False, use_vr=False, use_scene_info=True)
print(f"env created in {time.time() - t0:.1f}s (use_egl={use_egl})")

# pick the start of the first language-annotated window in the validation split
ann = np.load(split / "lang_annotations" / "auto_lang_ann.npy", allow_pickle=True).item()
(start, end) = ann["info"]["indx"][0]
task_name, text = ann["language"]["task"][0], ann["language"]["ann"][0]
print(f"annotation 0: task={task_name!r} text={text!r} frames {start}-{end}")
ep = np.load(split / f"episode_{start:07d}.npz")
print("episode keys:", sorted(ep.files))
env.reset(robot_obs=ep["robot_obs"], scene_obs=ep["scene_obs"])
start_info = env.get_info()

task_cfg = OmegaConf.load(ROOT / "third_party/calvin/calvin_env/conf/tasks/new_playtable_tasks.yaml")
task_oracle = hydra.utils.instantiate(task_cfg)

t0 = time.time()
n = 0
for i in range(start, end + 1):
    a = np.load(split / f"episode_{i:07d}.npz")["rel_actions"]
    obs, _, _, info = env.step(a)
    n += 1
dt = time.time() - t0
done = task_oracle.get_task_info(start_info, env.get_info())
print(f"replayed {n} recorded actions: {n / dt:.1f} steps/s ; oracle says completed={done} (annotated={task_name!r})")

rgb_s, rgb_g = obs["rgb_obs"]["rgb_static"], obs["rgb_obs"]["rgb_gripper"]
print("rgb_static", rgb_s.shape, "rgb_gripper", rgb_g.shape)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    ax[0].imshow(ep["rgb_static"]); ax[0].set_title("dataset frame")
    ax[1].imshow(rgb_s); ax[1].set_title(f"sim static ({'EGL' if use_egl else 'CPU'})")
    ax[2].imshow(rgb_g); ax[2].set_title("sim gripper")
    [a.axis("off") for a in ax]
    fig.savefig(ROOT / f"feasibility/calvin/smoke_frames_{'egl' if use_egl else 'cpu'}.png", dpi=80)
except Exception as e:  # noqa: BLE001
    print("plot skipped:", e)
print("DONE")
