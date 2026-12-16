"""Check that dev chains are valid official-style chains and disjoint from the official 1000.
Run (WSL 'calvin'): bash scripts/wsl_calvin_env.sh -m hvla.tests.test_dev_chains"""
import os
from calvin_agent.evaluation import multistep_sequences as ms
from hvla.eval.calvin_eval import dev_sequences
off = {tuple(c) for _, c in ms.get_sequences(1000)}
dev = dev_sequences(200)
assert len(dev) == 200 and not any(tuple(c) in off for _, c in dev)
assert all(ms.check_sequence(st, list(c)) for st, c in dev)
assert all(len({ms.task_categories[t] for t in c}) == 5 for _, c in dev)
print("dev chains OK: 200, valid, unique categories, disjoint from official; first:", dev[0][1])
os._exit(0)
