"""Build the RLBench keyframe dataset (PerAct-18) used by the planner, the executor and all direct baselines.

Per episode (PerAct split under hvla.paths.RLBENCH_PERACT, e.g. <...>/train/<task>/all_variations/...):
  * keyframes: PerAct heuristic (hvla.rlbench.keyframes); expert sub-goal breakdown (hvla.rlbench.subgoals;
    episodes that do not fit their template are skipped for all methods and listed in the manifest);
  * INPUT frames: step 0, every keyframe except the last, and every 10th step in between (PerAct's demo
    augmentation). Each input frame is paired with the NEXT keyframe as the target action;
  * per input frame we store: front/wrist RGB (PNG bytes, as released), front depth (metres, float16),
    front camera intrinsics/extrinsics, proprio (gripper pose 7 + gripper_open 1);
    target: next keyframe gripper pose (xyz + quaternion xyzw), gripper_open, ignore_collisions;
    language: the 3 variation descriptions; sub-goal of the segment containing the target keyframe,
    the full breakdown (for the planner) and `done` = target keyframe is the last of its segment.
Output: <out>/<split>/<task>.pkl.gz (list of episode dicts) + <out>/<split>/manifest.json.
Run (WSL rlbench_peract): bash scripts/wsl_rlbench_env.sh -m hvla.rlbench.build_dataset --split train
"""
import argparse
import glob
import gzip
import json
import os
import pickle

import numpy as np
from PIL import Image

from hvla import paths
from hvla.rlbench.keyframes import keypoint_discovery
from hvla.rlbench.subgoals import BreakdownMismatch, breakdown

AUG_EVERY = 10


def depth_m(path, near, far):
    """RLBench depth PNG -> metres (rlbench.backend.utils.image_to_float_array with DEPTH_SCALE = 2**24 - 1)."""
    from rlbench.backend.utils import image_to_float_array
    d = image_to_float_array(Image.open(path), 2 ** 24 - 1)
    return (near + d * (far - near)).astype(np.float16)


def episode_record(ep_dir, task):
    demo = pickle.load(open(os.path.join(ep_dir, "low_dim_obs.pkl"), "rb"))
    descs = pickle.load(open(os.path.join(ep_dir, "variation_descriptions.pkl"), "rb"))
    kfs = keypoint_discovery(demo)
    bd = breakdown(task, descs[0], demo, kfs)                      # may raise BreakdownMismatch
    seg_of = {k: j for j, (_, ks) in enumerate(bd) for k in ks}
    last_of_seg = {ks[-1] for _, ks in bd}
    inputs = [0] + kfs[:-1]
    prev = 0
    for k in kfs:                                                  # demo augmentation between keyframes
        inputs += list(range(prev + AUG_EVERY, k, AUG_EVERY))
        prev = k
    inputs = sorted(set(inputs))
    frames = []
    for t in inputs:
        nk = next(k for k in kfs if k > t)                         # next keyframe = target
        o, tgt = demo[t], demo[nk]
        m = o.misc
        frames.append({
            "t": t, "target_kf": nk,
            "front_png": open(os.path.join(ep_dir, "front_rgb", f"{t}.png"), "rb").read(),
            "wrist_png": open(os.path.join(ep_dir, "wrist_rgb", f"{t}.png"), "rb").read(),
            "front_depth": depth_m(os.path.join(ep_dir, "front_depth", f"{t}.png"),
                                   m["front_camera_near"], m["front_camera_far"]),
            "front_K": np.asarray(m["front_camera_intrinsics"], np.float32),
            "front_E": np.asarray(m["front_camera_extrinsics"], np.float32),
            "proprio": np.concatenate([o.gripper_pose, [o.gripper_open]]).astype(np.float32),
            "target_pose": np.asarray(tgt.gripper_pose, np.float32),
            "target_open": float(tgt.gripper_open),
            "target_ignore_coll": float(tgt.ignore_collisions),
            "segment": seg_of[nk], "done": nk in last_of_seg,
        })
    return {"task": task, "episode": os.path.basename(ep_dir), "descriptions": list(descs),
            "keyframes": kfs, "breakdown": [(p, ks) for p, ks in bd], "frames": frames}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--src", default=paths.RLBENCH_PERACT)
    ap.add_argument("--out", default=paths.RLBENCH_KEYFRAMES)
    ap.add_argument("--tasks", default="all")
    a = ap.parse_args()
    root = os.path.join(a.src, a.split)
    out_dir = os.path.join(a.out, a.split)
    os.makedirs(out_dir, exist_ok=True)
    man_path = os.path.join(out_dir, "manifest.json")
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else {}
    # only task directories (colab/stage_peract.sh leaves hidden '.<task>.unpacked' markers in the split folder,
    # which once produced empty junk manifest entries, Entry 31)
    manifest = {k: v for k, v in manifest.items() if not k.startswith(".")}
    tasks = (sorted(d for d in os.listdir(root) if not d.startswith(".") and os.path.isdir(os.path.join(root, d)))
             if a.tasks == "all" else a.tasks.split(","))
    for task in tasks:
        out = os.path.join(out_dir, f"{task}.pkl.gz")
        if task in manifest and os.path.exists(out):
            continue                                              # resumable: task already built
        eps = sorted(glob.glob(f"{root}/{task}/all_variations/episodes/episode*"),
                     key=lambda p: int(p.split("episode")[-1]))
        recs, skipped = [], []
        for e in eps:
            try:
                recs.append(episode_record(e, task))
            except BreakdownMismatch as m:
                skipped.append([os.path.basename(e), str(m)])
        with gzip.open(out + ".tmp", "wb", compresslevel=1) as f:
            pickle.dump(recs, f, protocol=4)
        os.replace(out + ".tmp", out)
        manifest[task] = {"episodes": len(recs), "skipped": skipped,
                          "transitions": sum(len(r["frames"]) for r in recs)}
        json.dump(manifest, open(man_path, "w"), indent=1)
        print(f"{a.split}/{task}: {len(recs)} episodes, {manifest[task]['transitions']} transitions, "
              f"{len(skipped)} skipped", flush=True)


if __name__ == "__main__":
    main()
