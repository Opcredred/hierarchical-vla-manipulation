"""CALVIN throughput benchmark: where does wall-clock time go?

Times, separately: imports, env construction, annotation loading, frame-file loading from
/mnt/d (Windows drive via 9p) vs. WSL-native disk, and pure env.step() (actions preloaded).
Used to estimate the cost of CALVIN's multi-step evaluation (1000 chains x 5 subtasks x
<=360 steps each) on this machine.
Usage: python -u bench_calvin.py [egl|noegl]
"""
import shutil
import sys
import time
from pathlib import Path

T0 = time.time()
def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)

import hydra  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
log("imports done")

use_egl = (sys.argv[1] if len(sys.argv) > 1 else "egl") == "egl"
split = Path("/mnt/d/VLA-/data/calvin/calvin_debug_dataset/validation")
cfg = OmegaConf.load(split / ".hydra" / "merged_config.yaml")
cfg.env.use_egl = use_egl
hydra.initialize(".")
t = time.time()
env = hydra.utils.instantiate(cfg.env, show_gui=False, use_vr=False, use_scene_info=True)
log(f"env constructed in {time.time() - t:.1f}s (egl={use_egl})")

t = time.time()
ann = np.load(split / "lang_annotations" / "auto_lang_ann.npy", allow_pickle=True).item()
log(f"auto_lang_ann.npy loaded in {time.time() - t:.1f}s ({len(ann['language']['ann'])} annotations)")
start, end = ann["info"]["indx"][0]

# frame-file loading: /mnt/d (drvfs/9p) vs WSL-native ext4
files = [split / f"episode_{i:07d}.npz" for i in range(start, end + 1)]
t = time.time()
acts = [np.load(f)["rel_actions"] for f in files]
t_d = time.time() - t
native = Path.home() / "calvin_bench_tmp"; native.mkdir(exist_ok=True)
for f in files[:20]:
    shutil.copy(f, native / f.name)
t = time.time()
_ = [np.load(native / f.name)["rel_actions"] for f in files[:20]]
t_n = (time.time() - t) / 20 * len(files)
shutil.rmtree(native)
log(f"load {len(files)} frame files: /mnt/d {t_d:.2f}s ({t_d / len(files) * 1e3:.0f} ms/file) | "
    f"native ext4 ~{t_n:.2f}s")

ep0 = np.load(files[0])
env.reset(robot_obs=ep0["robot_obs"], scene_obs=ep0["scene_obs"])
for rep in range(3):
    t = time.time()
    for a in acts:
        obs, *_ = env.step(a)
    dt = time.time() - t
    log(f"pure env.step x{len(acts)} (incl. static 200x200 + gripper 84x84 render): {len(acts) / dt:.1f} steps/s")
    env.reset(robot_obs=ep0["robot_obs"], scene_obs=ep0["scene_obs"])

sps = len(acts) / dt
worst = 1000 * 5 * 360
log(f"CALVIN full eval worst case {worst} steps -> {worst / sps / 3600:.1f} h ; "
    f"typical (~1/3 of budget used) -> {worst / 3 / sps / 3600:.1f} h ; 100 chains -> {worst / 10 / sps / 3600:.1f} h worst")
log("DONE")
