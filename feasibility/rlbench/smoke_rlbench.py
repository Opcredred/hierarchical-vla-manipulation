"""RLBench feasibility smoke test (WSL, env 'rlbench', CoppeliaSim V4.1.0).

* launches CoppeliaSim headless (offscreen OpenGL on WSLg display, GPU via Mesa d3d12)
* loads a simple task and multi-step tasks, prints their language descriptions
* generates live expert demonstrations (RLBench's built-in motion-planned demos)
* measures demo-generation time and policy-step throughput with a 128x128 front camera
Usage: python -u smoke_rlbench.py
"""
import time

import numpy as np
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import PutAllGroceriesInCupboard, ReachTarget, StackBlocks

T0 = time.time()
def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)

obs_cfg = ObservationConfig()
obs_cfg.set_all(False)
obs_cfg.front_camera.rgb = True
obs_cfg.front_camera.image_size = (128, 128)
obs_cfg.joint_positions = True
obs_cfg.gripper_open = True

env = Environment(action_mode=MoveArmThenGripper(JointVelocity(), Discrete()),
                  obs_config=obs_cfg, headless=True)
env.launch()
log("CoppeliaSim launched (headless)")

for task_cls in (ReachTarget, StackBlocks, PutAllGroceriesInCupboard):
    task = env.get_task(task_cls)
    descriptions, obs = task.reset()
    log(f"{task_cls.__name__}: reset OK, desc[0]={descriptions[0]!r}, "
        f"front_rgb={obs.front_rgb.shape}, mean_px={obs.front_rgb.mean():.1f}")
    t = time.time()
    try:
        demo = task.get_demos(1, live_demos=True)[0]
        log(f"  live demo generated in {time.time() - t:.1f}s, length={len(demo)} steps")
    except Exception as e:  # noqa: BLE001 - report demo failures (motion planning can fail)
        log(f"  demo FAILED after {time.time() - t:.1f}s: {type(e).__name__}: {e}")
    task.reset()
    t, n = time.time(), 50
    for _ in range(n):
        a = np.concatenate([np.random.uniform(-0.1, 0.1, 7), [1.0]])
        obs, reward, terminate = task.step(a)
    log(f"  random policy: {n / (time.time() - t):.1f} steps/s")

env.shutdown()
log("DONE")
