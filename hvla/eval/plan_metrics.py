"""Plan-accuracy metrics from logged planner calls (proposal O3; definitions in docs/EXPERIMENT_PLAN.md §6).

For every planner call logged by HierarchicalAgent during a CALVIN rollout we know:
  plan              generated sub-goal phrases (parsed)
  oracle_progress   index of the sub-task the benchmark oracle is waiting for (logging only)
  symbolic_state    CALVIN condition dict of the scene at that moment (hvla.calvin.symbolic)
The expert breakdown at that moment is the remaining official chain, chain[oracle_progress:]
(P2), or [subtask] under P1, where each rollout covers a single sub-task.

Metrics (aggregated over all calls; also over initial calls only, t = 0):
  subgoal_validity   multiset precision |pred ∩ expert| / |pred|   (recall reported as subgoal_recall)
  exact_plan         pred == expert
  action_validity    fraction of generated sub-goals that are executable robot skills: parse to one
                     of the 34 CALVIN tasks AND satisfy their official precondition in the state where
                     they would run (the state after symbolically applying the preceding valid steps)
  sequence_validity  fraction of plans in which every step is executable in order (logically ordered)
  parse_rate         fraction of generated sub-goals that parse to a CALVIN task at all
Needs the official task model (WSL env 'calvin').
"""
import collections
import json
from pathlib import Path
from typing import Dict, List

from hvla.calvin import symbolic


def call_metrics(plan: List[str], expert: List[str], state: Dict) -> Dict:
    tasks = [symbolic.phrase_to_task(p) for p in plan]
    parsed = [t for t in tasks if t is not None]
    exp_c, pred_c = collections.Counter(expert), collections.Counter(tasks)
    inter = sum(min(pred_c[t], exp_c[t]) for t in exp_c)
    ok_steps = symbolic.check_plan(dict(state), parsed) if state is not None else [False] * len(parsed)
    return {
        "n_pred": len(plan),
        "subgoal_precision_num": inter, "subgoal_recall_den": len(expert),
        "exact": int(tasks == expert),
        "n_parsed": len(parsed),
        "n_action_valid": sum(ok_steps),
        "sequence_valid": int(len(parsed) == len(plan) and all(ok_steps)),
    }


def aggregate(records: List[Dict], protocol: str) -> Dict:
    out = {}
    for scope in ("all_calls", "initial_calls"):
        acc = collections.Counter()
        n_calls = 0
        for r in records:
            chain = r["subtasks"]
            for c in r.get("planner_calls", []):
                if scope == "initial_calls" and c["reason"] != "start":
                    continue
                prog = c["oracle_progress"] or 0
                expert = chain[prog:] if protocol == "P2" else [chain[prog]]
                m = call_metrics(c["plan"], expert, c["symbolic_state"])
                acc.update(m)
                n_calls += 1
        if n_calls == 0:
            continue
        out[scope] = {
            "n_calls": n_calls,
            "subgoal_validity": acc["subgoal_precision_num"] / max(1, acc["n_pred"]),
            "subgoal_recall": acc["subgoal_precision_num"] / max(1, acc["subgoal_recall_den"]),
            "exact_plan": acc["exact"] / n_calls,
            "parse_rate": acc["n_parsed"] / max(1, acc["n_pred"]),
            "action_validity": acc["n_action_valid"] / max(1, acc["n_pred"]),
            "sequence_validity": acc["sequence_valid"] / n_calls,
        }
    return out


def from_run_dir(run_dir: str, protocol: str) -> Dict:
    recs = []
    for p in sorted(Path(run_dir).glob("chains.w*.jsonl")):
        recs += [json.loads(l) for l in open(p)]
    return aggregate(recs, protocol)
