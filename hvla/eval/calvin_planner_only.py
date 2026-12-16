"""'Planner-only' evaluation on CALVIN (approved ablation A2): plan quality without any executor.

For each of the 1000 official chains: reset the official eval env to the chain's initial state, render the
static camera, give the planner the P2 compound instruction (the five official validation sentences, never
seen in training) and memory = [] -> plan. Scored against the official chain with CALVIN's symbolic model
(hvla/eval/plan_metrics.py): subgoal validity/recall, exact plan, parse rate, action validity, sequence
validity. Output: <out>/planner_only.json (+ per-chain plans in planner_only_chains.jsonl).
Run (WSL 'calvin'): bash scripts/wsl_calvin_env.sh -m hvla.eval.calvin_planner_only --planner <ckpt> --out <dir>
"""
import argparse
import json
import os
import sys
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-chains", type=int, default=1000)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from calvin_agent.evaluation.multistep_sequences import get_sequences
    from calvin_agent.evaluation.utils import get_env_state_for_initial_condition
    from omegaconf import OmegaConf
    from hvla.calvin import sim
    from hvla.eval.calvin_eval import CONNECTIVE, META
    from hvla.eval.calvin_planner_agent import load_planner
    from hvla.eval.plan_metrics import aggregate

    env = sim.make_env(os.path.join(META, "task_D_D", "validation"))
    val = OmegaConf.load(sim.CALVIN_ROOT / "calvin_models/conf/annotations/new_playtable_validation.yaml")
    planner = load_planner(a.planner)
    os.makedirs(a.out, exist_ok=True)
    recs = []
    with open(os.path.join(a.out, "planner_only_chains.jsonl"), "w") as f:
        for i, (init, chain) in enumerate(get_sequences(1000)[: a.num_chains]):
            r, s = get_env_state_for_initial_condition(init)
            obs = env.reset(robot_obs=r, scene_obs=s)
            instr = CONNECTIVE.join(val[t][0] for t in chain)
            plan, raw = planner.plan(instr, obs, [])
            rec = {"chain": i, "subtasks": list(chain), "instruction": instr,
                   "planner_calls": [{"plan": plan, "raw": raw, "reason": "start", "oracle_progress": 0,
                                      "symbolic_state": dict(init)}]}
            f.write(json.dumps(rec) + "\n")
            recs.append(rec)
    summary = {"n_chains": len(recs), "plan_metrics": aggregate(recs, "P2")}
    json.dump(summary, open(os.path.join(a.out, "planner_only.json"), "w"), indent=2)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
