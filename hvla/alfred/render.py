"""Re-render ALFRED expert trajectories (approved decision A6: official replay instead of the 116 GB download).

Uses the calls of ALFRED's gen/scripts/augment_trajectories.py (non-smooth navigation, as in ALFRED's
leaderboard evaluation): reset scene -> restore_scene(object poses, toggles, dirty/empty) -> init_action ->
set_task -> step every expert low-level api_action. Before each action, and once after the last, the 300x300 RGB
frame is saved (JPEG q95). Per trajectory we store frames + ALFRED's own action/mask/high_idx annotations and
whether the replay reached the goal (goal_satisfied); trajectories whose replay fails are flagged.
Output: <out>/<split>/<task_dir>__<trial>.npz  {frames: object array of JPEG bytes, meta: JSON}
Failures (exceptions) go to <out>/<split>/_failed.w<wid>of<nw>.jsonl (rewritten each run; failed trajectories are
retried on the next run). After an exception THOR is restarted (a crashed Unity player fails every later call).
Resumable (existing outputs are skipped); parallel via --wid/--nw.
--finalize writes <out>/<split>.complete once every trajectory is rendered or recorded as failed.
Run (WSL 'alfred', DISPLAY=:0, GPU GL): bash scripts/wsl_alfred_env.sh -m hvla.alfred.render --split train --wid 0 --nw 2
Colab: bash colab/alfred_render.sh train <nw>
"""
import argparse
import glob
import io
import json
import os
import signal
import sys
import time
import traceback

if hasattr(signal, "SIGALRM"):
    def _sigalrm_handler(signum, frame):
        raise TimeoutError("Trajectory render timed out (>90s)")
    signal.signal(signal.SIGALRM, _sigalrm_handler)

import numpy as np
from PIL import Image

from hvla import paths
from hvla.alfred.common import make_env

ALFRED_ROOT = paths.ALFRED_ROOT
sys.path += [ALFRED_ROOT, os.path.join(ALFRED_ROOT, "gen")]


class _Args:
    reward_config = os.path.join(ALFRED_ROOT, "models/config/rewards.json")


def jpeg(frame):
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def render_one(env, traj):
    sc = traj["scene"]
    env.reset("FloorPlan%d" % sc["scene_num"])
    env.restore_scene(sc["object_poses"], sc["object_toggles"], sc["dirty_and_empty"])
    env.step(dict(sc["init_action"]))
    env.set_task(traj, _Args(), reward_type="dense")
    if float(np.asarray(env.last_event.frame).mean()) < 1.0:
        raise RuntimeError("black frame after scene setup (renderer / X display problem)")
    frames, fails = [], 0
    for ll in traj["plan"]["low_actions"]:
        frames.append(jpeg(env.last_event.frame))
        cmd = {k: ll["api_action"][k] for k in ["action", "objectId", "receptacleObjectId", "placeStationary", "forceAction"]
               if k in ll["api_action"]}
        ev = env.step(cmd)
        fails += int(not ev.metadata["lastActionSuccess"])
    frames.append(jpeg(env.last_event.frame))
    return frames, fails, bool(env.get_goal_satisfied())


def list_trajs(data, split):
    cache = os.path.join(data, f"trajs_{split}.json")
    if os.path.exists(cache):
        try:
            return json.load(open(cache))
        except Exception:
            pass
    trajs = sorted(glob.glob(os.path.join(data, split, "*", "*", "traj_data.json")))
    if trajs:
        try:
            json.dump(trajs, open(cache + ".tmp", "w"))
            os.replace(cache + ".tmp", cache)
        except Exception:
            pass
    return trajs


def out_name(p):
    return f"{p.split(os.sep)[-3]}__{p.split(os.sep)[-2]}.npz"


def finalize(a):
    trajs = list_trajs(a.data, a.split)
    out_dir = os.path.join(a.out, a.split)
    have = set(os.listdir(out_dir)) if os.path.isdir(out_dir) else set()
    failed = {}
    for f in glob.glob(os.path.join(out_dir, "_failed.w*.jsonl")):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                failed[r["name"]] = r["error"]
    rendered = [p for p in trajs if out_name(p) in have]
    missing = [p for p in trajs if out_name(p) not in have and out_name(p) not in failed]
    summ = {"split": a.split, "trajectories": len(trajs), "rendered": len(rendered), "failed": len(failed),
            "missing": len(missing), "failed_names": sorted(failed)}
    print(json.dumps({k: v for k, v in summ.items() if k != "failed_names"}), flush=True)
    if trajs and not missing:
        json.dump(summ, open(os.path.join(a.out, f"{a.split}.complete"), "w"), indent=1)
        return 0
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=paths.ALFRED_JSON)
    ap.add_argument("--out", default=paths.ALFRED_RENDERS)
    ap.add_argument("--split", default="train")
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--nw", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="render at most N trajectories (smoke tests)")
    ap.add_argument("--finalize", action="store_true")
    a = ap.parse_args()
    if a.finalize:
        sys.stdout.flush()
        os._exit(finalize(a))
    trajs = list_trajs(a.data, a.split)
    mine = [p for i, p in enumerate(trajs) if i % a.nw == a.wid]
    if a.limit:
        mine = mine[:a.limit]
    out_dir = os.path.join(a.out, a.split)
    os.makedirs(out_dir, exist_ok=True)
    have = set(os.listdir(out_dir))
    ffail = open(os.path.join(out_dir, f"_failed.w{a.wid}of{a.nw}.jsonl"), "w")
    env = make_env()
    t0, n = time.time(), 0
    for p in mine:
        task_dir, trial = p.split(os.sep)[-3], p.split(os.sep)[-2]
        dst = os.path.join(out_dir, out_name(p))
        if out_name(p) in have:
            continue
        traj = json.load(open(p))
        try:
            if hasattr(signal, "alarm"):
                signal.alarm(90)
            frames, fails, ok = render_one(env, traj)
            if hasattr(signal, "alarm"):
                signal.alarm(0)
        except Exception as e:  # noqa: BLE001 - record, restart THOR, continue
            if hasattr(signal, "alarm"):
                signal.alarm(0)
            print(f"FAILED {task_dir}/{trial}: {e}", flush=True)
            ffail.write(json.dumps({"name": out_name(p), "error": f"{type(e).__name__}: {str(e)[:200]}"}) + "\n")
            ffail.flush()
            try:
                env.stop()
            except Exception:  # noqa: BLE001
                pass
            env = make_env()
            continue
        meta = {"task_dir": task_dir, "trial": trial, "task_type": traj["task_type"], "scene": traj["scene"]["scene_num"],
                "replay_goal_satisfied": ok, "replay_failed_actions": fails,
                "low_actions": [{"action": l["discrete_action"]["action"], "args": l["discrete_action"]["args"],
                                 "high_idx": l["high_idx"]} for l in traj["plan"]["low_actions"]],
                "high_pddl": [{"action": h["discrete_action"]["action"], "args": h["discrete_action"]["args"]}
                              for h in traj["plan"]["high_pddl"]],
                "anns": [{"goal": x["task_desc"], "steps": x["high_descs"]} for x in traj["turk_annotations"]["anns"]]}
        tmp = dst + ".tmp.npz"
        np.savez(tmp, frames=np.array(frames, dtype=object), meta=np.array(json.dumps(meta)))
        os.replace(tmp, dst)
        n += 1
        if n % 25 == 0:
            print(f"[w{a.wid}] {n} rendered, {(time.time() - t0) / n:.1f} s/traj", flush=True)
    print(f"[w{a.wid}] done: {n} trajectories rendered this run", flush=True)
    env.stop()


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
