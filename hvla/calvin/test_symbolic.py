"""Validate hvla.calvin.symbolic.symbolic_state against CALVIN's official initial conditions.

For each of the 1000 official evaluation chains (calvin_agent.evaluation.multistep_sequences.
get_sequences), the official helper get_env_state_for_initial_condition() turns the chain's
condition dict into (robot_obs, scene_obs). We reset the official eval env (scene D, validation
config) to that state and require symbolic_state(env.get_info()) == condition, both right after
reset and after one no-op step (the first thing a rollout does). Also sanity-checks the task
model wrappers on each chain (every official chain must be executable step by step).

Run (WSL env 'calvin'):  bash scripts/wsl_calvin_env.sh -m hvla.calvin.test_symbolic [--n 1000]
"""
import argparse
import collections
import os

import numpy as np

from hvla import paths
from hvla.calvin import sim, symbolic

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--meta", default=os.path.join(paths.CALVIN_META, "task_D_D", "validation"))
a = ap.parse_args()

from calvin_agent.evaluation.multistep_sequences import get_sequences  # noqa: E402
from calvin_agent.evaluation.utils import get_env_state_for_initial_condition  # noqa: E402

seqs = get_sequences(1000)[: a.n]
env = sim.make_env(a.meta)
surfaces = sim.scene_surfaces(env)
print("scene surfaces:", surfaces, flush=True)
NOOP = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64)  # relative action, gripper open

mism = {"reset": collections.Counter(), "step": collections.Counter()}
prov_count = {"reset": collections.Counter(), "step": collections.Counter()}
examples, plan_bad = [], 0
for i, (cond, chain) in enumerate(seqs):
    robot_obs, scene_obs = get_env_state_for_initial_condition(cond)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
    for when in ("reset", "step"):
        if when == "step":
            env.step(NOOP)
        st, prov = symbolic.symbolic_state(env.get_info(), surfaces)
        for k, v in cond.items():
            if st.get(k) != v:
                mism[when][k] += 1
                if len(examples) < 8:
                    examples.append((i, when, k, v, st.get(k), prov.get(k)))
        prov_count[when].update(prov.values())
    if not all(symbolic.check_plan(dict(cond), chain)):
        plan_bad += 1
    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{len(seqs)} checked; mismatches reset={sum(mism['reset'].values())} "
              f"step={sum(mism['step'].values())}", flush=True)

for when in ("reset", "step"):
    n_bad = sum(mism[when].values())
    print(f"[{when}] field mismatches: {n_bad} over {len(seqs)} states x {len(seqs[0][0])} fields "
          f"{dict(mism[when])}; block evidence: {dict(prov_count[when])}")
print("mismatch examples (chain, when, field, official, ours, evidence):", examples)
print(f"official chains not executable under our wrappers: {plan_bad}/{len(seqs)}")
print("RESULT:", "PASS" if sum(mism["step"].values()) == 0 and plan_bad == 0 else "FAIL")
os._exit(0)
