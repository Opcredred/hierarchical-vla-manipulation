"""Dev tool: apply hvla.rlbench.subgoals.breakdown to every episode of a PerAct split and report, per task,
how many episodes fit their template, plus example breakdowns and mismatch reasons.
Run (WSL rlbench_peract): bash scripts/wsl_rlbench_env.sh -m hvla.tools.check_rlbench_breakdowns [split]
"""
import collections
import glob
import os
import pickle
import sys

from hvla.rlbench.keyframes import keypoint_discovery
from hvla.rlbench.subgoals import BreakdownMismatch, breakdown

split = sys.argv[1] if len(sys.argv) > 1 else "test"
ROOT = f"/mnt/e/VLA-DATASET/rlbench/peract/{split}"
tot_ok = tot = 0
for task in sorted(os.listdir(ROOT)):
    eps = sorted(glob.glob(f"{ROOT}/{task}/all_variations/episodes/episode*"))
    ok, reasons, example = 0, collections.Counter(), None
    for e in eps:
        demo = pickle.load(open(f"{e}/low_dim_obs.pkl", "rb"))
        desc = pickle.load(open(f"{e}/variation_descriptions.pkl", "rb"))[0]
        try:
            b = breakdown(task, desc, demo, keypoint_discovery(demo))
            ok += 1
            example = example or (desc, [(p, len(k)) for p, k in b])
        except BreakdownMismatch as m:
            reasons[str(m)[:90]] += 1
    tot_ok += ok; tot += len(eps)
    print(f"{task:30s} {ok}/{len(eps)} fit | e.g. {example}")
    for r, c in reasons.most_common(3):
        print(f"{'':32s}mismatch x{c}: {r}")
print(f"TOTAL {tot_ok}/{tot} episodes fit their template ({100 * tot_ok / max(1, tot):.1f}%)")
