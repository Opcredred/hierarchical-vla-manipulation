"""Dev tool: which windows' tasks are NOT executable from their extracted symbolic start state,
and which precondition fields fail? (Diagnoses 'skipped_not_executable' in compose_chains.)
Run (WSL 'calvin'): bash scripts/wsl_calvin_env.sh -m hvla.tools.why_not_executable"""
import collections, json, os
import numpy as np
from calvin_agent.evaluation import multistep_sequences as ms
L = np.load("/mnt/d/VLA-/data/calvin/labels/task_D_D_training_labels.npz")
by_task, fields = collections.Counter(), collections.Counter()
for t, s in zip(L["task"], L["sym_start"]):
    t, S = str(t), json.loads(s)
    if ms.valid_task(S, ms.tasks[t]):
        continue
    by_task[t] += 1
    # closest condition entry: which fields fail?
    best = min(ms.tasks[t], key=lambda e: sum(not (S.get(k) == v if not isinstance(v, list) else S.get(k) in v) for k, v in e["condition"].items()))
    for k, v in best["condition"].items():
        if not (S.get(k) == v if not isinstance(v, list) else S.get(k) in v):
            fields[f"{t}:{k} need {v} got {S.get(k)}"] += 1
print("not executable by task:", by_task.most_common(12))
print("failing fields:", fields.most_common(15))
os._exit(0)
