"""Dev tool: print the structure of CALVIN's env.get_info() and the ABC scene_info mapping.

Used once to design hvla/data/calvin_labels.py (exact completion frames + symbolic states).
Run in WSL env 'calvin':  python -m hvla.tools.inspect_calvin_info
"""
import os
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

ROOT = Path("/mnt/d/VLA-")
split = ROOT / "data/calvin/calvin_debug_dataset/validation"
cfg = OmegaConf.load(split / ".hydra" / "merged_config.yaml")
cfg.env.use_egl = True
hydra.initialize(".")
env = hydra.utils.instantiate(cfg.env, show_gui=False, use_vr=False, use_scene_info=True)
ep = np.load(sorted(split.glob("episode_*.npz"))[0])
env.reset(robot_obs=ep["robot_obs"], scene_obs=ep["scene_obs"])
info = env.get_info()


def show(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict):
            print(f"{pre}{k}/")
            show(v, pre + "  ")
        else:
            s = np.asarray(v)
            print(f"{pre}{k}: {s.dtype} {s.shape} {np.round(s, 3).tolist() if s.size <= 7 else ''}")


show(info)
print("scene_obs layout (24):", np.round(ep["scene_obs"], 3).tolist())
print("env.scene_cfg name:", cfg.env.scene_cfg.get("name", "?") if "scene_cfg" in cfg.env else "?")
for sp in ("task_ABC_D", "task_D_D"):
    p = ROOT / f"data/calvin/fetch_state/meta/{sp}/training/scene_info.npy"
    if p.exists():
        print(sp, "scene_info:", np.load(p, allow_pickle=True).item())
os._exit(0)  # EGL teardown can hang on WSL
