"""Equivalence check: vectorised runner (calvin_vec_eval.py, K=1) vs the official-code runner
(calvin_eval.py) on the same checkpoint and chains. Compares per-chain success and per-sub-task steps.
Usage (any python): python -m hvla.tests.test_vec_equivalence <official_run_dir> <vec_run_dir>
"""
import glob
import json
import sys


def load(d):
    out = {}
    for p in glob.glob(f"{d}/chains.w*.jsonl"):
        for line in open(p):
            r = json.loads(line)
            out[r["chain"]] = (r["success"], r["steps"])
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b))
same = [c for c in common if a[c] == b[c]]
print(f"{len(common)} common chains; identical (success + steps): {len(same)}")
for c in common:
    if a[c] != b[c]:
        print(f"  chain {c}: official-runner {a[c]}  vs  vectorised {b[c]}")
print("EQUIVALENT" if len(same) == len(common) and common else "DIFFERENT")
