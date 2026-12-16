"""Ignore-collisions labels in PerAct's convention (Entry 42): flag of the step BEFORE the target keyframe.

PerAct (agents/peract_bc/launch_utils.py, _get_action) labels the keyframe action's ignore_collisions with
`demo[keypoint - 1].ignore_collisions`: RLBench records the flag of the waypoint being moved to on the observations of
that motion, and at the keyframe itself it can already hold the NEXT motion's flag. hvla.rlbench.build_dataset took
it at the keyframe (store label `ignore_coll`); the two differ on 8% of test keyframes (34% for stack_blocks).

This tool computes the PerAct-convention label for every transition of the training store from the raw demos (read
straight from the PerAct zips on Drive, only low_dim_obs.pkl per episode) and writes <store>/coll_kfm1.npy next to
arrays.npz (the store itself is not modified, so earlier checkpoints stay reproducible). It checks that the
keyframe-convention flag it recomputes equals the stored `ignore_coll` for every transition (alignment check).
Run (rlbench env, unpickling needs rlbench): bash colab/env.sh rlbench -m hvla.rlbench.coll_labels [--also <dir>]
"""
import argparse
import json
import os
import pickle
import zipfile

import numpy as np

from hvla import paths
from hvla.rlbench.keyframes import keypoint_discovery


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=os.path.join(paths.RLBENCH_STORE, "train"))
    ap.add_argument("--zips", default=os.path.join(paths.RLBENCH_PERACT_ZIPS, "train"))
    ap.add_argument("--also", default=os.path.join(paths.DATA, "rlbench", "store", "train"),
                    help="second copy of the store (Drive backup) that gets the same file")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.store, "meta.json")))
    old = np.load(os.path.join(a.store, "arrays.npz"))["ignore_coll"]
    new = np.full(len(meta), np.nan, np.float32)
    by_task = {}
    for i, m in enumerate(meta):
        by_task.setdefault(m["task"], []).append(i)
    mismatch, changed = 0, {}
    for task, idx in sorted(by_task.items()):
        z = zipfile.ZipFile(os.path.join(a.zips, f"{task}.zip"))
        cache = {}
        for i in idx:
            ep = meta[i]["episode"]
            if ep not in cache:
                low = pickle.loads(z.read(f"{task}/all_variations/episodes/{ep}/low_dim_obs.pkl"))
                cache[ep] = (low, keypoint_discovery(low))
            low, kfs = cache[ep]
            nk = next(k for k in kfs if k > meta[i]["t"])
            mismatch += int(float(low[nk].ignore_collisions) != float(old[i]))
            new[i] = float(low[nk - 1].ignore_collisions)
        ch = int(np.sum(new[idx] != old[idx]))
        changed[task] = f"{ch}/{len(idx)}"
        print(f"{task}: {len(cache)} episodes, {len(idx)} transitions, label changed on {ch}", flush=True)
    assert not np.isnan(new).any(), "some transitions were not labelled"
    report = {"transitions": len(meta), "alignment_mismatches": mismatch,
              "changed": int(np.sum(new != old)), "changed_frac": round(float(np.mean(new != old)), 4), "by_task": changed}
    print(json.dumps(report), flush=True)
    assert mismatch == 0, "recomputed keyframe-convention flags differ from the store: episodes misaligned"
    for d in [a.store] + ([a.also] if a.also and os.path.isdir(a.also) else []):
        np.save(os.path.join(d, "coll_kfm1.npy.tmp.npy"), new)
        os.replace(os.path.join(d, "coll_kfm1.npy.tmp.npy"), os.path.join(d, "coll_kfm1.npy"))
        json.dump(report, open(os.path.join(d, "coll_kfm1.json"), "w"), indent=1)
        print("wrote", os.path.join(d, "coll_kfm1.npy"), flush=True)


if __name__ == "__main__":
    main()
