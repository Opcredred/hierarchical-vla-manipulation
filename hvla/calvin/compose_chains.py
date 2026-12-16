"""Compose planner-training examples from CALVIN annotated windows (approved decision A3).

Each example = (instruction, memory, image frame, target plan):
  instruction  compound instruction for a chain T_1..T_n, built from TRAINING phrasings
               (new_playtable.yaml) joined by a random training connective. n=1 gives a
               single-task instruction, as in the standard protocol.
  memory       T_1..T_{k-1} (sub-goals already completed)
  frame        a frame at the start of the window of T_k, which shows the real scene state
  target       remaining plan T_k..T_n ([] = task finished) as canonical phrases

How chains are made consistent with the real image (window start state S_w, task T_w):
  * suffix T_{k+1..n}: sampled FORWARD from apply(S_w, T_w) with CALVIN's official task model;
  * prefix T_1..T_{k-1}: sampled BACKWARD. A predecessor P of S under task t is accepted only
    if the official model maps P --t--> S exactly, so the prefix leads to exactly S_w;
  * all tasks in a chain have distinct task categories (the constraint of the official chain
    generator, calvin_agent/evaluation/multistep_sequences.py).
  * Leakage guard: any composed 5-task sequence identical to one of the 1000 official evaluation
    chains is rejected, and validation sentences are never used.
Also emitted:
  * "real" examples from consecutive windows in the play data (gap ≤ 64 frames, second window starting
    after the first's completion), where the memory really happened just before the image;
  * "end" examples: image at the completion of the chain's last task, memory = whole chain, target [].

Run (WSL env 'calvin', needs the official task model + labels from hvla/calvin/labels.py):
  bash scripts/wsl_calvin_env.sh -m hvla.calvin.compose_chains --split task_D_D --part training
Output: data/calvin/planner/<split>_<part>.jsonl  (one JSON example per line)
"""
import argparse
import json
import os
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from hvla import paths
from hvla.calvin import symbolic

TRAIN_CONNECTIVES = [", then ", " and then ", ". then ", ", after that ", " then ", ", and afterwards "]
LEN_PROBS = {1: 0.15, 2: 0.15, 3: 0.15, 4: 0.15, 5: 0.40}


def official():
    from calvin_agent.evaluation import multistep_sequences as ms
    return ms


def predecessors(state, task):
    """All states P with official apply(P, task) == state (exact inverse of the task model)."""
    ms = official()
    out = []
    for entry in ms.tasks[task]:
        cond, eff = entry["condition"], entry["effect"]
        if any(state.get(k) != v for k, v in eff.items()):
            continue
        cands = [deepcopy(state)]
        for k, v in cond.items():  # predecessor must satisfy the condition
            vals = v if isinstance(v, list) else [v]
            cands = [dict(c, **{k: val}) for c in cands for val in vals]
        for P in cands:
            if ms.check_condition(P, cond) and ms.update_state(P, eff) == state:
                out.append(P)
    return out


def sample_suffix(rng, state, n, used_cats):
    ms = official()
    seq = []
    for _ in range(n):
        opts = [t for t in ms.tasks if ms.task_categories[t] not in used_cats and ms.valid_task(state, ms.tasks[t])]
        if not opts:
            return None
        t = rng.choice(opts)
        state = ms.valid_task(state, ms.tasks[t])[0]
        used_cats = used_cats | {ms.task_categories[t]}
        seq.append(t)
    return seq


def sample_prefix(rng, state, k, used_cats):
    ms = official()
    rev = []
    for _ in range(k):
        opts = []
        for t in ms.tasks:
            if ms.task_categories[t] in used_cats:
                continue
            for P in predecessors(state, t):
                opts.append((t, P))
        if not opts:
            return None
        t, P = rng.choice(opts)
        rev.append(t)
        used_cats = used_cats | {ms.task_categories[t]}
        state = P
    return rev[::-1]


def instruction(rng, chain, phrases):
    parts = [rng.choice(phrases[t]) for t in chain]
    s = parts[0]
    for p in parts[1:]:
        s += rng.choice(TRAIN_CONNECTIVES) + p
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="task_D_D")
    ap.add_argument("--part", default="training")
    ap.add_argument("--labels", default=paths.CALVIN_LABELS)
    ap.add_argument("--out", default=paths.CALVIN_PLANNER)
    ap.add_argument("--per-window", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ms = official()
    rng = random.Random(a.seed)
    phrases = yaml.safe_load(open(paths.CALVIN_TRAIN_ANN))
    eval_chains = {tuple(c) for _, c in ms.get_sequences(1000)}
    L = np.load(os.path.join(a.labels, f"{a.split}_{a.part}_labels.npz"))
    starts, ends, comps = L["start"], L["end"], L["completion"]
    tasks = [str(t) for t in L["task"]]
    sym = [json.loads(s) for s in L["sym_start"]]
    os.makedirs(a.out, exist_ok=True)
    fout = open(Path(a.out) / f"{a.split}_{a.part}.jsonl", "w")
    stats = {"composed": 0, "end": 0, "real": 0, "rejected_eval_overlap": 0, "skipped_not_executable": 0, "failed": 0}

    def emit(kind, w, frame, chain, k):
        fout.write(json.dumps({"kind": kind, "window": int(w), "frame": int(frame), "chain": chain, "k": k,
                               "instruction": instruction(rng, chain, phrases), "memory": chain[:k],
                               "target": chain[k:]}) + "\n")
        stats[kind] += 1

    for w in range(len(tasks)):
        S, T = sym[w], tasks[w]
        if not symbolic.executable(S, T):
            stats["skipped_not_executable"] += 1
            continue
        after = symbolic.apply(S, T)
        for _ in range(a.per_window):
            n = rng.choices(list(LEN_PROBS), weights=list(LEN_PROBS.values()))[0]
            k = rng.randrange(n)
            cats = {ms.task_categories[T]}
            suffix = sample_suffix(rng, after, n - k - 1, cats)
            if suffix is None:
                stats["failed"] += 1
                continue
            prefix = sample_prefix(rng, S, k, cats | {ms.task_categories[t] for t in suffix})
            if prefix is None:
                stats["failed"] += 1
                continue
            chain = prefix + [T] + suffix
            if len(chain) == 5 and tuple(chain) in eval_chains:
                stats["rejected_eval_overlap"] += 1
                continue
            frame = int(starts[w]) + rng.randint(0, 3)
            emit("composed", w, frame, chain, k)
            if k == n - 1:  # chain ends with this window: also teach "done" from the post-completion image
                fr = int(comps[w]) if comps[w] >= 0 else int(ends[w])
                emit("end", w, min(fr + rng.randint(0, 3), int(ends[w])), chain, n)
    # real consecutive chains (memory genuinely happened before the image)
    order = np.argsort(starts)
    for i in range(len(order) - 1):
        w1, w2 = order[i], order[i + 1]
        c1 = comps[w1] if comps[w1] >= 0 else ends[w1]
        gap = starts[w2] - c1
        if 0 <= gap <= 64 and symbolic.executable(sym[w2], tasks[w2]) and \
                ms.task_categories[tasks[w1]] != ms.task_categories[tasks[w2]]:
            chain = [tasks[w1], tasks[w2]]
            emit("real", w2, int(starts[w2]) + rng.randint(0, 3), chain, 1)
    fout.close()
    print(f"{a.split}/{a.part}: {stats}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
