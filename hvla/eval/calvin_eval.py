"""CALVIN long-horizon evaluation: P1 (official protocol) and P2 (compound instruction).

P1 = the official CALVIN protocol, run with the official code:
     calvin_agent.evaluation.evaluate_policy.evaluate_sequence() on the official
     get_sequences(1000) chains, val annotations, task oracle and EP_LEN=360. Nothing re-implemented.
P2 = compound-instruction protocol (approved A1, docs/EXPERIMENT_PLAN.md §3.3): same chains, initial
     states, oracle and 360-step budget per sub-task, but the agent gets ONE instruction for the whole
     chain (the five official validation sentences joined by ", then "). It is reset once per chain and
     never told when a sub-task is completed. Chain score = consecutive sub-tasks confirmed by the oracle.

Chains are split across workers (chain i handled by worker i % nw); each worker writes a JSONL of
per-chain results, and `--merge` combines them and reports success rates at 1..5, average length, and
steps per completed sub-task.

Run (WSL env 'calvin'), e.g. executor-only on P1 with 2 workers:
  bash scripts/calvin_eval.sh --protocol P1 --agent executor --executor runs/calvin/executor_D_s0/ckpt_last.pt \
       --out results/calvin/P1_executor_D_s0 --num-chains 1000 --nw 2
"""
import argparse
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

from hvla import paths

META = paths.CALVIN_META
CONNECTIVE = ", then "


def compound_instruction(chain, val_annotations):
    return CONNECTIVE.join(val_annotations[t][0] for t in chain)


def run_p2_chain(env, agent, oracle, initial_state, chain, val_annotations, ep_len, get_env_state):
    """P2 rollout of one chain. Mirrors evaluate_policy.evaluate_sequence/rollout, except the
    instruction is the compound sentence, the agent is reset once, and sub-task boundaries are hidden."""
    robot_obs, scene_obs = get_env_state(initial_state)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
    instr = compound_instruction(chain, val_annotations)
    agent.reset()
    obs = env.get_obs()
    steps = []
    for i_sub, subtask in enumerate(chain):
        start_info = env.get_info()
        agent.oracle_progress = i_sub  # logging only (plan metrics); never used by the agent
        ok = False
        for step in range(ep_len):
            action = agent.step(obs, instr)
            obs, _, _, info = env.step(action)
            if oracle.get_task_info_for_set(start_info, info, {subtask}):
                ok = True
                steps.append(step + 1)
                break
        if not ok:
            return len(steps), steps, instr
    return len(steps), steps, instr


class StepCounter:
    """Wraps an agent to record per-subtask step counts under P1 (official loop calls reset per subtask)."""

    def __init__(self, agent):
        self.agent, self.counts = agent, []

    def reset(self):  # the official P1 loop calls reset() once per sub-task
        self.counts.append(0)
        self.agent.reset()
        self.agent.oracle_progress = len(self.counts) - 1  # logging only (plan metrics)

    def step(self, obs, lang):
        self.counts[-1] += 1
        return self.agent.step(obs, lang)


def build_agent(a, env):
    from hvla.eval.calvin_policies import ExecutorPolicy, HierarchicalAgent
    stats = os.path.join(META, a.train_split, "training", "statistics.yaml")
    ex = ExecutorPolicy(a.executor, stats)
    if a.agent == "executor":
        return ex
    if a.agent == "hierarchical":
        from hvla.eval.calvin_planner_agent import load_planner
        from hvla.calvin import sim, symbolic
        planner = load_planner(a.planner, variant=a.planner_variant)
        ag = HierarchicalAgent(planner, ex, use_memory=not a.no_memory)
        surfaces = sim.scene_surfaces(env)
        ag.symbolic_state_fn = lambda: symbolic.symbolic_state(env.get_info(), surfaces)[0]
        return ag
    raise ValueError(a.agent)


def worker(a):
    from omegaconf import OmegaConf
    import hydra
    from calvin_agent.evaluation.multistep_sequences import get_sequences
    from calvin_agent.evaluation.utils import get_env_state_for_initial_condition
    from calvin_agent.evaluation import evaluate_policy as official
    from hvla.calvin import sim

    env = sim.make_env(os.path.join(META, "task_D_D", "validation"))  # official eval env: scene D, val config
    conf = sim.CALVIN_ROOT / "calvin_models" / "conf"
    oracle = hydra.utils.instantiate(OmegaConf.load(sim.CALVIN_ROOT / "calvin_env/conf/tasks/new_playtable_tasks.yaml"))
    val_ann = OmegaConf.load(conf / "annotations/new_playtable_validation.yaml")
    seqs = get_sequences(1000)[: a.num_chains] if a.chain_set == "official" else dev_sequences(a.num_chains)
    agent = build_agent(a, env)
    os.makedirs(a.out, exist_ok=True)
    out_path = Path(a.out) / f"chains.w{a.wid}of{a.nw}.jsonl"
    done_ids = set()
    if out_path.exists():
        done_ids = {json.loads(l)["chain"] for l in open(out_path)}
    fout = open(out_path, "a")
    t0, n = time.time(), 0
    for i, (init, chain) in enumerate(seqs):
        if i % a.nw != a.wid or i in done_ids:
            continue
        if hasattr(agent, "log"):
            agent.log = []
        if a.protocol == "P1":
            counter = StepCounter(agent)
            # `plans` must be a defaultdict(list), exactly as in the official evaluate_policy()
            res = official.evaluate_sequence(env, counter, oracle, init, chain, val_ann, defaultdict(list), False)
            steps = counter.counts[:res]
            instr = None
        else:
            res, steps, instr = run_p2_chain(env, agent, oracle, init, chain, val_ann, official.EP_LEN,
                                             get_env_state_for_initial_condition)
        rec = {"chain": i, "initial_state": init, "subtasks": list(chain), "success": int(res), "steps": steps,
               "instruction": instr}
        if hasattr(agent, "log"):
            rec["planner_calls"] = agent.log
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        n += 1
        if n % 10 == 0 or a.num_chains <= 20:
            print(f"[w{a.wid}] {n} chains, {(time.time() - t0) / n:.1f} s/chain", flush=True)
    os._exit(0)


def dev_sequences(n):
    """Development chains for tuning decisions, disjoint from the official 1000 test chains.
    Uses the official generator's own per-state sampler (multistep_sequences.get_sequences_for_state2),
    the official initial-state set and the official validity checks, but different seeds (10_000 + i).
    Any chain identical to an official evaluation chain is dropped."""
    from itertools import product
    from calvin_agent.evaluation import multistep_sequences as ms
    official = {tuple(c) for _, c in ms.get_sequences(1000)}
    cond = {"led": [0, 1], "lightbulb": [0, 1], "slider": ["right", "left"], "drawer": ["closed", "open"],
            "red_block": ["table", "slider_right", "slider_left"], "blue_block": ["table", "slider_right", "slider_left"],
            "pink_block": ["table", "slider_right", "slider_left"], "grasped": [0]}
    f = lambda l: l.count("table") in [1, 2] and l.count("slider_right") < 2 and l.count("slider_left") < 2
    states = [dict(zip(cond.keys(), v)) for v in product(*cond.values()) if f(v)]
    out, i = [], 0
    while len(out) < n:
        st = states[i % len(states)]
        for seq in ms.get_sequences_for_state2((st, 1, 10_000 + i)):
            if tuple(seq) not in official:
                out.append((st, tuple(seq)))
        i += 1
    return out[:n]


def merge(a):
    recs = {}
    for p in sorted(Path(a.out).glob("chains.w*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            recs[r["chain"]] = r
    res = np.array([recs[k]["success"] for k in sorted(recs)])
    sr = [(res >= i).mean() for i in range(1, 6)]
    steps = [s for r in recs.values() for s in r["steps"]]
    summary = {"protocol": a.protocol, "n_chains": len(res), "success_at": [round(float(x), 4) for x in sr],
               "avg_len": round(float(res.mean()), 4),
               "avg_len_ci95": [round(float(x), 4) for x in bootstrap_ci(res)],
               "steps_per_completed_subtask_mean": round(float(np.mean(steps)), 1) if steps else None,
               "complete": len(res) == a.num_chains}
    if any("planner_calls" in r for r in recs.values()):
        from hvla.eval.plan_metrics import aggregate
        summary["plan_metrics"] = aggregate(list(recs.values()), a.protocol)
    json.dump(summary, open(Path(a.out) / "summary.json", "w"), indent=2)
    print(json.dumps(summary))


def bootstrap_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["P1", "P2"], required=True)
    ap.add_argument("--agent", choices=["executor", "hierarchical"], required=True)
    ap.add_argument("--executor", required=True)
    ap.add_argument("--planner", default=None)
    ap.add_argument("--planner-variant", default="full")
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--train-split", default="task_D_D", help="split whose statistics.yaml normalizes proprio")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-chains", type=int, default=1000)
    ap.add_argument("--chain-set", choices=["official", "dev"], default="official",
                    help="official = the 1000 CALVIN test chains; dev = disjoint chains for tuning decisions")
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--nw", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge(a)
    try:
        worker(a)
    except Exception:  # noqa: BLE001 - the EGL context can hang the interpreter on exit after a crash
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
