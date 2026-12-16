"""Vectorised CALVIN evaluation: K environments per process, one batched policy forward per step.

Why: batch-1 inference is starved when the GPU is also training (measured 71 ms/step inference + 70 ms
env.step, RESEARCH_LOG Entry 18), and every extra worker process costs ~1.7 GB of the 7.7 GB WSL RAM.
Stepping K envs per process and batching their policy calls amortises both.

Protocol semantics are IDENTICAL to hvla/eval/calvin_eval.py (P1 = official evaluate_sequence/rollout;
P2 = compound instruction), per chain:
  P1: env.reset(get_env_state_for_initial_condition(init)); for each sub-task: obs = env.get_obs();
      agent.reset(); start_info = env.get_info(); up to EP_LEN steps of
      action = agent(obs, val_ann[subtask][0]); obs, _, _, info = env.step(action);
      success if oracle.get_task_info_for_set(start_info, info, {subtask}); the chain stops at first failure.
  P2: one reset per chain, instruction = CONNECTIVE.join(val sentences), sub-task boundaries hidden.
Equivalence check: with --k 1 this runner reproduces calvin_eval.py chain-for-chain
(hvla/tests/test_vec_equivalence.py). With K > 1, batched GPU numerics differ at bf16 round-off level,
so single trajectories can differ slightly while protocol and statistics are unchanged.

Output format = calvin_eval.py (chains.w<i>of<n>.jsonl), so calvin_eval.py --merge works unchanged.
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
import torch
import yaml

from hvla import paths
from hvla.eval.calvin_eval import CONNECTIVE, META, dev_sequences
from hvla.eval.calvin_policies import load_executor


class BatchedExecutor:
    """One executor model serving K slots; per-slot ACT temporal ensembling (same math as ExecutorPolicy)."""

    def __init__(self, ckpt, stats_yaml, k, device=None, ensemble_m=0.1):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_executor(ckpt, device)
        st = yaml.safe_load(open(stats_yaml))["robot_obs"][0]
        self.mean, self.std = np.array(st["mean"], np.float32), np.array(st["std"], np.float32)
        self.H, self.m, self.device = self.model.cfg.chunk, ensemble_m, device
        self.t = [0] * k
        self.buf = [[] for _ in range(k)]
        self.done_prob = [0.0] * k

    def reset(self, i):
        self.t[i], self.buf[i], self.done_prob[i] = 0, [], 0.0

    @torch.no_grad()
    def act(self, slots, obs_list, texts):
        st = torch.from_numpy(np.stack([o["rgb_obs"]["rgb_static"] for o in obs_list])).to(self.device)
        gr = torch.from_numpy(np.stack([o["rgb_obs"]["rgb_gripper"] for o in obs_list])).to(self.device)
        st = st.permute(0, 3, 1, 2).float() / 255.0
        gr = gr.permute(0, 3, 1, 2).float() / 255.0
        pr = torch.from_numpy(np.stack([((o["robot_obs"] - self.mean) / self.std).astype(np.float32)
                                        for o in obs_list])).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            out = self.model(st, gr, pr, list(texts))
        chunks = out["actions"].float().cpu().numpy()
        dps = torch.sigmoid(out["done_logit"].float()).cpu().numpy()
        actions = []
        for j, i in enumerate(slots):
            self.done_prob[i] = float(dps[j])
            self.buf[i].append((self.t[i], chunks[j]))
            self.buf[i] = [(t0, c) for t0, c in self.buf[i] if self.t[i] - t0 < self.H]
            preds = [c[self.t[i] - t0] for t0, c in self.buf[i]]
            w = np.exp(-self.m * np.arange(len(preds)))
            a = (np.stack(preds) * w[:, None]).sum(0) / w.sum()
            self.t[i] += 1
            actions.append(np.concatenate([np.clip(a[:6], -1, 1), [1.0 if a[6] > 0 else -1.0]]))
        return actions


class SlotHierarchical:
    """Per-slot planner state machine with EXACTLY the logic of calvin_policies.HierarchicalAgent,
    split around the (batched) executor call: text(...) before, after(...) after the executor step."""

    def __init__(self, planner, ex: BatchedExecutor, i, done_threshold=0.5, done_patience=2,
                 subgoal_timeout=360, min_steps=5, use_memory=True):
        self.planner, self.ex, self.i = planner, ex, i
        self.done_threshold, self.done_patience = done_threshold, done_patience
        self.subgoal_timeout, self.min_steps, self.use_memory = subgoal_timeout, min_steps, use_memory
        self.log = []
        self.reset()

    def reset(self):
        self.memory, self.current, self.steps_in_sg, self.done_count = [], None, 0, 0
        self.global_step, self.idle = 0, False
        self.ex.reset(self.i)

    def _replan(self, obs, instruction, reason):
        mem = list(self.memory) if self.use_memory else []
        plan, raw = self.planner.plan(instruction, obs, mem)
        self.log.append({"step": self.global_step, "memory": list(self.memory), "plan": plan, "raw": raw,
                         "reason": reason, "oracle_progress": getattr(self, "oracle_progress", None),
                         "symbolic_state": getattr(self, "symbolic_state_fn", lambda: None)()})
        self.current = plan[0] if plan else None
        self.idle = self.current is None
        self.steps_in_sg, self.done_count = 0, 0
        self.ex.reset(self.i)

    def text(self, obs, instruction):
        """Returns the executor text for this step, or None if the agent is idle (task declared done)."""
        if self.current is None and not self.idle:
            self._replan(obs, instruction, "start")
        return None if self.idle else self.current

    def idle_action(self, obs):
        self.global_step += 1
        return np.array([0, 0, 0, 0, 0, 0, obs["robot_obs"][-1] if obs["robot_obs"][-1] != 0 else 1.0])

    def after(self, obs, instruction):
        self.steps_in_sg += 1
        self.global_step += 1
        if self.ex.done_prob[self.i] > self.done_threshold and self.steps_in_sg >= self.min_steps:
            self.done_count += 1
        else:
            self.done_count = 0
        if self.done_count >= self.done_patience:
            self.memory.append(self.current)
            self._replan(obs, instruction, "done")
        elif self.steps_in_sg >= self.subgoal_timeout:
            self._replan(obs, instruction, "timeout")


class BatchedRT1:
    """RT-1 (reimplemented) serving K slots. Per slot: a history of the last 6 static frames; at the
    start of an episode/sub-task the history is padded by repeating the first frame, as in training
    (hvla.data.calvin_dataset.CalvinHistoryDataset). Language = precomputed USE embedding of the
    instruction (hvla/tools/use_embeddings.py)."""

    def __init__(self, ckpt, k, device=None, use_path=paths.CALVIN_USE):
        from hvla.models.rt1 import RT1, RT1Config
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt, map_location="cpu")
        self.model = RT1(RT1Config(**ck["config"]))
        self.model.load_state_dict(ck["model"])
        self.model = self.model.to(device).eval()
        d = np.load(use_path)
        self.use = {str(t): e for t, e in zip(d["strings"], d["emb"])}
        self.T, self.device = self.model.cfg.history, device
        self.hist = [[] for _ in range(k)]
        self.done_prob = [0.0] * k

    def reset(self, i):
        self.hist[i] = []

    @torch.no_grad()
    def act(self, slots, obs_list, texts):
        imgs, langs = [], []
        for i, o, t in zip(slots, obs_list, texts):
            self.hist[i].append(o["rgb_obs"]["rgb_static"])
            self.hist[i] = self.hist[i][-self.T:]
            h = [self.hist[i][0]] * (self.T - len(self.hist[i])) + self.hist[i]
            imgs.append(np.stack(h))
            if t not in self.use:
                raise KeyError(f"no USE embedding for instruction {t!r}")
            langs.append(self.use[t])
        x = torch.from_numpy(np.stack(imgs)).to(self.device).permute(0, 1, 4, 2, 3).float() / 255.0
        lang = torch.from_numpy(np.stack(langs)).to(self.device)
        out = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            for b in range(len(slots)):  # the port's inference path is written for batch 1
                a = self.model.act_sequence(x[b:b + 1], lang[b:b + 1])
                out.append(np.concatenate([np.clip(a[:6], -1, 1), [1.0 if a[6] > 0 else -1.0]]))
        return out


class SlotExecutorOnly:
    """Executor fed the raw instruction (no planner), for the executor/flat/'executor-only' rows."""

    def __init__(self, ex: BatchedExecutor, i):
        self.ex, self.i, self.log = ex, i, None

    def reset(self):
        self.ex.reset(self.i)

    def text(self, obs, instruction):
        return instruction

    def after(self, obs, instruction):
        pass


def run(a):
    from omegaconf import OmegaConf
    import hydra
    from calvin_agent.evaluation.multistep_sequences import get_sequences
    from calvin_agent.evaluation.utils import get_env_state_for_initial_condition
    from calvin_agent.evaluation import evaluate_policy as official
    from hvla.calvin import sim, symbolic

    ep_len = official.EP_LEN
    envs = [sim.make_env(os.path.join(META, "task_D_D", "validation")) for _ in range(a.k)]
    oracle = hydra.utils.instantiate(OmegaConf.load(sim.CALVIN_ROOT / "calvin_env/conf/tasks/new_playtable_tasks.yaml"))
    val_ann = OmegaConf.load(sim.CALVIN_ROOT / "calvin_models/conf/annotations/new_playtable_validation.yaml")
    seqs = get_sequences(1000)[: a.num_chains] if a.chain_set == "official" else dev_sequences(a.num_chains)
    if a.agent == "rt1":
        ex = BatchedRT1(a.executor, a.k)
    else:
        ex = BatchedExecutor(a.executor, os.path.join(META, a.train_split, "training", "statistics.yaml"), a.k)
    if a.agent == "hierarchical":
        from hvla.eval.calvin_planner_agent import load_planner
        planner = load_planner(a.planner)
        agents = [SlotHierarchical(planner, ex, i, done_threshold=a.done_threshold,
                                   done_patience=a.done_patience, min_steps=a.min_steps,
                                   use_memory=not a.no_memory) for i in range(a.k)]
        surf = sim.scene_surfaces(envs[0])
        for i, ag in enumerate(agents):
            ag.symbolic_state_fn = (lambda e: (lambda: symbolic.symbolic_state(e.get_info(), surf)[0]))(envs[i])
    else:
        agents = [SlotExecutorOnly(ex, i) for i in range(a.k)]

    os.makedirs(a.out, exist_ok=True)
    out_path = Path(a.out) / f"chains.w{a.wid}of{a.nw}.jsonl"
    # chains finished by ANY earlier worker file (the worker count may change between runs, e.g. laptop -> Colab)
    done_ids = {json.loads(l)["chain"] for p in Path(a.out).glob("chains.w*.jsonl") for l in open(p) if l.strip()}
    queue = [i for i in range(len(seqs)) if i % a.nw == a.wid and i not in done_ids]
    fout = open(out_path, "a")
    slot = [None] * a.k  # per slot: dict(chain, sub, step, start_info, obs, steps, instr)
    t0, n_done = time.time(), 0

    def start_subtask(i):
        s = slot[i]
        s["obs"] = envs[i].get_obs()
        if a.protocol == "P1":
            agents[i].reset()                        # official loop: model.reset() per sub-task
        agents[i].oracle_progress = s["sub"]          # logging only
        s["start_info"] = envs[i].get_info()
        s["step"] = 0

    def start_chain(i):
        c = queue.pop(0)
        init, chain = seqs[c]
        r, sc = get_env_state_for_initial_condition(init)
        envs[i].reset(robot_obs=r, scene_obs=sc)
        slot[i] = {"chain": c, "init": init, "subtasks": list(chain), "sub": 0, "steps": [],
                   "instr": CONNECTIVE.join(val_ann[t][0] for t in chain) if a.protocol == "P2" else None}
        if agents[i].log is not None:
            agents[i].log = []
        if a.protocol == "P2":
            agents[i].reset()                         # one reset per chain
        start_subtask(i)

    def finish_chain(i):
        nonlocal n_done
        s = slot[i]
        rec = {"chain": s["chain"], "initial_state": s["init"], "subtasks": s["subtasks"], "success": len(s["steps"]),
               "steps": s["steps"], "instruction": s["instr"]}
        if agents[i].log is not None:
            rec["planner_calls"] = agents[i].log
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        slot[i] = None
        n_done += 1
        if n_done % 10 == 0:
            print(f"[w{a.wid}] {n_done} chains, {(time.time() - t0) / n_done:.1f} s/chain", flush=True)

    while queue or any(s is not None for s in slot):
        for i in range(a.k):
            if slot[i] is None and queue:
                start_chain(i)
        active = [i for i in range(a.k) if slot[i] is not None]
        texts, run_ids, actions = {}, [], {}
        for i in active:
            s = slot[i]
            lang = s["instr"] if a.protocol == "P2" else val_ann[s["subtasks"][s["sub"]]][0]
            s["lang"] = lang
            txt = agents[i].text(s["obs"], lang)
            if txt is None:
                actions[i] = agents[i].idle_action(s["obs"])
            else:
                texts[i] = txt
                run_ids.append(i)
        if run_ids:
            acts = ex.act(run_ids, [slot[i]["obs"] for i in run_ids], [texts[i] for i in run_ids])
            for i, act in zip(run_ids, acts):
                actions[i] = act
        for i in active:
            s = slot[i]
            if i in texts:  # same order as HierarchicalAgent.step: executor step -> (re)plan -> env.step
                agents[i].after(s["obs"], s["lang"])
            obs, _, _, info = envs[i].step(actions[i])
            s["obs"] = obs
            s["step"] += 1
            if oracle.get_task_info_for_set(s["start_info"], info, {s["subtasks"][s["sub"]]}):
                s["steps"].append(s["step"])
                s["sub"] += 1
                if s["sub"] == len(s["subtasks"]):
                    finish_chain(i)
                else:
                    start_subtask(i)
            elif s["step"] >= ep_len:
                finish_chain(i)
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["P1", "P2"], required=True)
    ap.add_argument("--agent", choices=["executor", "hierarchical", "rt1"], required=True,
                    help="executor = executor/flat model fed the raw instruction; rt1 = RT-1 (--executor = RT-1 ckpt)")
    ap.add_argument("--executor", required=True)
    ap.add_argument("--planner", default=None)
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--train-split", default="task_D_D")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-chains", type=int, default=1000)
    ap.add_argument("--chain-set", choices=["official", "dev"], default="official")
    ap.add_argument("--k", type=int, default=4, help="environments per process")
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--nw", type=int, default=1)
    ap.add_argument("--done-threshold", type=float, default=0.5)
    ap.add_argument("--done-patience", type=int, default=2)
    ap.add_argument("--min-steps", type=int, default=5)
    a = ap.parse_args()
    try:
        run(a)
    except Exception:  # noqa: BLE001 - EGL may hang the interpreter on exit after a crash
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
