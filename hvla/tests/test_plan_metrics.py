"""Unit tests for plan metrics and canonical phrases (WSL env 'calvin', needs the official task model).
Run: bash scripts/wsl_calvin_env.sh -m hvla.tests.test_plan_metrics
"""
import os

from calvin_agent.evaluation.multistep_sequences import get_sequences

from hvla.calvin import symbolic
from hvla.data.calvin_dataset import task_phrase as ds_phrase
from hvla.eval.plan_metrics import call_metrics

# 1. the training-side and simulator-side canonical phrase functions must agree for all 34 tasks
for t in symbolic.all_tasks():
    assert ds_phrase(t) == symbolic.task_phrase(t), t
    assert symbolic.phrase_to_task(symbolic.task_phrase(t)) == t, t

init, chain = get_sequences(1000)[0]
chain = list(chain)
phr = [symbolic.task_phrase(t) for t in chain]

# 2. perfect plan
m = call_metrics(phr, chain, init)
assert m["exact"] == 1 and m["n_action_valid"] == 5 and m["sequence_valid"] == 1, m

# 3. wrong order: 'place_in_slider' (needs a grasped block) before 'lift_red_block_slider'
bad = [phr[0], phr[1], phr[3], phr[2], phr[4]]
m = call_metrics(bad, chain, init)
assert m["sequence_valid"] == 0 and m["n_action_valid"] < 5 and m["subgoal_precision_num"] == 5, m

# 4. unparseable sub-goal counts against parse rate and validity
m = call_metrics(phr[:2] + ["dance around"], chain, init)
assert m["n_parsed"] == 2 and m["n_pred"] == 3 and m["sequence_valid"] == 0, m
print("chain 0:", chain)
print("ALL PLAN-METRIC TESTS PASSED")
os._exit(0)
