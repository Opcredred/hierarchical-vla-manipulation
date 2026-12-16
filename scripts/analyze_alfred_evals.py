import glob
import os
import json
from collections import defaultdict

p = r"G:\My Drive\VLA-project\results\alfred"

for split in ["valid_seen", "valid_unseen"]:
    print("=" * 60)
    print(f"SPLIT: {split.upper()}")
    print("=" * 60)
    for arm in ["flat_g_s0", "hierarchical_g_s0"]:
        dir_p = os.path.join(p, split, arm)
        files = glob.glob(os.path.join(dir_p, "episodes.*.jsonl"))
        recs = []
        for f in sorted(files):
            for l in open(f, encoding="utf-8", errors="replace"):
                if l.strip():
                    try:
                        recs.append(json.loads(l))
                    except Exception:
                        pass
        n = len(recs)
        succ = sum(1 for r in recs if r.get("success"))
        sr = succ / max(n, 1) * 100
        gc_comp = sum(r.get("completed_goal_conditions", 0) for r in recs)
        gc_tot = sum(r.get("total_goal_conditions", 0) for r in recs)
        gc_sr = gc_comp / max(gc_tot, 1) * 100
        mean_steps = sum(r.get("steps", 0) for r in recs) / max(n, 1)

        stops = defaultdict(int)
        for r in recs:
            stops[r.get("stop_reason", "unknown")] += 1

        by_type = defaultdict(lambda: {"n": 0, "succ": 0, "gc": 0, "tot_gc": 0})
        for r in recs:
            t = r.get("type", "unknown")
            by_type[t]["n"] += 1
            if r.get("success"):
                by_type[t]["succ"] += 1
            by_type[t]["gc"] += r.get("completed_goal_conditions", 0)
            by_type[t]["tot_gc"] += r.get("total_goal_conditions", 0)

        print(f"Arm: {arm} (total {n} episodes)")
        print(f"  Success Rate: {succ}/{n} ({sr:.2f}%)")
        print(f"  Goal Condition Success Rate: {gc_comp}/{gc_tot} ({gc_sr:.2f}%)")
        print(f"  Mean Steps: {mean_steps:.2f}")
        print(f"  Stop Modes: {dict(stops)}")
        print("  Task Breakdown:")
        for t, s in sorted(by_type.items()):
            t_sr = s["succ"] / max(s["n"], 1) * 100
            t_gc = s["gc"] / max(s["tot_gc"], 1) * 100
            print(f"    {t:28s}: n={s['n']:3d}, SR={s['succ']}/{s['n']} ({t_sr:.1f}%), GC={t_gc:.1f}%")
        print()
