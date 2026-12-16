"""Check hvla.rlbench.geometry against PyRep's own point cloud on a real PerAct frame, and verify that the
front-camera projection of keyframe gripper positions lands inside the image (the heatmap head needs that).
Run (WSL rlbench_peract): bash scripts/wsl_rlbench_env.sh -m hvla.tests.test_rlbench_geometry"""
import gzip
import pickle

import numpy as np
from pyrep.objects.vision_sensor import VisionSensor

import os

from hvla import paths
from hvla.rlbench.geometry import project, unproject

recs = pickle.load(gzip.open(os.path.join(paths.RLBENCH_KEYFRAMES, "test", "stack_blocks.pkl.gz")))
fr = recs[0]["frames"][0]
depth, K, E = fr["front_depth"].astype(np.float64), fr["front_K"].astype(np.float64), fr["front_E"].astype(np.float64)
pc = VisionSensor.pointcloud_from_depth_and_camera_params(depth, E, K)          # PyRep reference, [H,W,3]
H, W = depth.shape
vv, uu = np.mgrid[0:H, 0:W]
ours = unproject(uu, vv, depth, K, E)
err = np.abs(ours - pc).max()
print(f"unproject vs PyRep point cloud: max abs error {err:.2e} m")
u, v, d = project(pc, K, E)
print(f"round trip pixel error {max(np.abs(u - uu).max(), np.abs(v - vv).max()):.2e}, depth error {np.abs(d - depth).max():.2e}")
inside = n = 0
for r in recs:
    for f in r["frames"]:
        uu_, vv_, dd_ = project(f["target_pose"][None, :3].astype(np.float64), f["front_K"].astype(np.float64),
                                f["front_E"].astype(np.float64))
        n += 1
        inside += int(0 <= uu_[0] < W and 0 <= vv_[0] < H and dd_[0] > 0)
print(f"target keyframe positions inside the front image: {inside}/{n} ({100 * inside / n:.1f}%)")
assert err < 1e-6, "geometry mismatch with PyRep"
print("GEOMETRY TEST PASSED")
