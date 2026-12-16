"""ALFRED feasibility: replay official expert trajectories in AI2-THOR 2.1.0 and check that
ALFRED's own PDDL goal checker reports success.

This is the real test that ALFRED can run here: it exercises scene restoration, object
interaction (pickup/put/open/toggle/slice/clean/heat/cool) and goal evaluation, using the
same calls as ALFRED's official gen/scripts/augment_trajectories.py (non-smooth navigation).
Usage (env 'alfred', WSL, DISPLAY=:0):
  ALFRED_ROOT=/mnt/d/VLA-/third_party/alfred python replay_expert.py --split valid_seen --n 10
"""
import argparse
import glob
import json
import os
import random
import sys
import time

ALFRED_ROOT = os.environ["ALFRED_ROOT"]
sys.path += [ALFRED_ROOT, os.path.join(ALFRED_ROOT, "gen")]
from env.thor_env import ThorEnv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/mnt/e/VLA-DATASET/alfred/json_2.1.0")
ap.add_argument("--split", default="valid_seen")
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()


class Args:  # the fields ALFRED's task classes read
    reward_config = os.path.join(ALFRED_ROOT, "models/config/rewards.json")


trajs = sorted(glob.glob(os.path.join(a.data, a.split, "*", "*", "traj_data.json")))
random.Random(a.seed).shuffle(trajs)
print(f"{a.split}: {len(trajs)} trajectories; replaying {a.n}", flush=True)
env = ThorEnv()
ok, n_steps, t0 = 0, 0, time.time()
for path in trajs[:a.n]:
    traj = json.load(open(path))
    sc = traj["scene"]
    env.reset("FloorPlan%d" % sc["scene_num"])
    env.restore_scene(sc["object_poses"], sc["object_toggles"], sc["dirty_and_empty"])
    env.step(dict(sc["init_action"]))
    env.set_task(traj, Args(), reward_type="dense")
    fails = 0
    for ll in traj["plan"]["low_actions"]:
        cmd = {k: ll["api_action"][k] for k in ["action", "objectId", "receptacleObjectId", "placeStationary", "forceAction"]
               if k in ll["api_action"]}
        ev = env.step(cmd)
        fails += int(not ev.metadata["lastActionSuccess"])
        n_steps += 1
    sat = env.get_goal_satisfied()
    gc = env.get_goal_conditions_met()
    ok += int(sat)
    print(f"  {traj['task_type']:32s} FloorPlan{sc['scene_num']:<4d} steps={len(traj['plan']['low_actions']):3d} "
          f"subgoals={len(traj['plan']['high_pddl']):2d} failed_actions={fails} goal_satisfied={sat} goal_conditions={gc}",
          flush=True)
dt = time.time() - t0
print(f"RESULT: {ok}/{a.n} expert replays satisfy the goal; {n_steps / dt:.1f} steps/s incl. resets", flush=True)
env.stop()
os._exit(0)
