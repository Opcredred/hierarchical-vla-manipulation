"""Dev tool: where does CALVIN closed-loop evaluation time go? Times env.step (physics + 2 camera renders)
vs executor inference per step, over N steps of an official initial state.
Run (WSL 'calvin'): bash scripts/wsl_calvin_env.sh -m hvla.tools.profile_calvin_eval --executor <ckpt>
"""
import argparse
import os
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--executor", required=True)
ap.add_argument("--steps", type=int, default=200)
a = ap.parse_args()
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from calvin_agent.evaluation.multistep_sequences import get_sequences  # noqa: E402
from calvin_agent.evaluation.utils import get_env_state_for_initial_condition  # noqa: E402
from hvla.calvin import sim  # noqa: E402
from hvla.eval.calvin_policies import ExecutorPolicy  # noqa: E402

env = sim.make_env("/mnt/d/VLA-/data/calvin/fetch_state/meta/task_D_D/validation")
pol = ExecutorPolicy(a.executor, "/mnt/d/VLA-/data/calvin/fetch_state/meta/task_D_D/training/statistics.yaml")
init, chain = get_sequences(1000)[0]
r, s = get_env_state_for_initial_condition(init)
obs = env.reset(robot_obs=r, scene_obs=s)
t_pol, t_env = [], []
for i in range(a.steps):
    t0 = time.time(); act = pol.step(obs, "open the drawer"); t1 = time.time()
    obs, *_ = env.step(act); t2 = time.time()
    if i >= 10:  # skip warm-up
        t_pol.append(t1 - t0); t_env.append(t2 - t1)
t_pol, t_env = np.array(t_pol) * 1e3, np.array(t_env) * 1e3
print(f"policy inference: mean {t_pol.mean():.1f} ms (p95 {np.percentile(t_pol, 95):.1f}); "
      f"env.step: mean {t_env.mean():.1f} ms (p95 {np.percentile(t_env, 95):.1f}); "
      f"=> {1000 / (t_pol.mean() + t_env.mean()):.1f} steps/s")
os._exit(0)
