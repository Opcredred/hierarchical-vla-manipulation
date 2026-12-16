"""Agents for CALVIN closed-loop evaluation (WSL env 'calvin', Python 3.8).

All agents implement the official CalvinBaseModel interface used by
calvin_agent/evaluation/evaluate_policy.py:  reset()  and  step(obs, instruction) -> action (7,).

ExecutorPolicy       the executor alone. Its text input is whatever instruction it is given; used as
                     the proposal's "executor-only" condition when fed raw instructions.
HierarchicalAgent    planner + executor (proposal O1/O2). The planner is (re)invoked at the start and
                     whenever the executor reports its sub-goal done or times out; completed sub-goals
                     are kept as the planner's memory. Every planner call is logged for plan metrics.
"""
import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml

from hvla.models.executor import Executor, ExecutorConfig


def load_executor(ckpt_path: str, device=None) -> Executor:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = ExecutorConfig(**json.loads(ck["config"]))
    model = Executor(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


class ExecutorPolicy:
    """Executor with ACT-style temporal ensembling of predicted action chunks."""

    def __init__(self, ckpt_path: str, stats_yaml: str, device=None, ensemble_m: float = 0.1):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_executor(ckpt_path, device)
        self.device = device
        st = yaml.safe_load(open(stats_yaml))["robot_obs"][0]
        self.mean = np.array(st["mean"], dtype=np.float32)
        self.std = np.array(st["std"], dtype=np.float32)
        self.H = self.model.cfg.chunk
        self.m = ensemble_m
        self.reset()

    def reset(self):
        self.t = 0
        self.buf = []  # list of (t0, chunk [H,7])
        self.last_done_prob = 0.0

    @torch.no_grad()
    def predict(self, obs: Dict, text: str):
        st = torch.from_numpy(np.ascontiguousarray(obs["rgb_obs"]["rgb_static"])).to(self.device)
        gr = torch.from_numpy(np.ascontiguousarray(obs["rgb_obs"]["rgb_gripper"])).to(self.device)
        st = st.permute(2, 0, 1)[None].float() / 255.0
        gr = gr.permute(2, 0, 1)[None].float() / 255.0
        pr = torch.from_numpy(((obs["robot_obs"] - self.mean) / self.std).astype(np.float32))[None].to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            out = self.model(st, gr, pr, [text])
        return out["actions"][0].float().cpu().numpy(), float(torch.sigmoid(out["done_logit"][0].float()))

    def step(self, obs: Dict, text: str) -> np.ndarray:
        chunk, done_p = self.predict(obs, text)
        self.last_done_prob = done_p
        self.buf.append((self.t, chunk))
        self.buf = [(t0, c) for t0, c in self.buf if self.t - t0 < self.H]
        # ACT temporal ensembling: w_i = exp(-m * i), i = 0 for the OLDEST prediction covering t
        preds = [c[self.t - t0] for t0, c in self.buf]
        w = np.exp(-self.m * np.arange(len(preds)))
        a = (np.stack(preds) * w[:, None]).sum(0) / w.sum()
        self.t += 1
        action = np.concatenate([np.clip(a[:6], -1, 1), [1.0 if a[6] > 0 else -1.0]])
        return action


class HierarchicalAgent:
    """Planner + executor, closed-loop re-planning (the proposal's "planning mode at each step").

    planner: object with plan(instruction, obs, memory) -> (list of sub-goal phrases, raw text).
             Its first sub-goal is executed. An empty plan means the planner declares the task done.
    Re-planning is triggered when the executor's done probability exceeds `done_threshold` for
    `done_patience` consecutive steps (the sub-goal is then appended to memory), or when a sub-goal
    exceeds `subgoal_timeout` steps (the sub-goal is NOT added to memory).
    """

    def __init__(self, planner, executor: ExecutorPolicy, done_threshold: float = 0.5, done_patience: int = 2,
                 subgoal_timeout: int = 360, min_steps: int = 5, use_memory: bool = True):
        self.planner, self.executor = planner, executor
        self.done_threshold, self.done_patience = done_threshold, done_patience
        self.subgoal_timeout, self.min_steps = subgoal_timeout, min_steps
        self.use_memory = use_memory
        self.log = []  # planner calls: dicts with step, memory, plan, raw, reason
        self.reset()

    def reset(self):
        self.memory, self.current, self.steps_in_sg, self.done_count = [], None, 0, 0
        self.global_step, self.idle = 0, False
        self.executor.reset()

    def _replan(self, obs, instruction, reason):
        mem = list(self.memory) if self.use_memory else []
        plan, raw = self.planner.plan(instruction, obs, mem)
        # `oracle_progress` (index of the sub-task the benchmark oracle is currently waiting for) and the
        # symbolic state are set by the evaluation runner for LOGGING ONLY (plan metrics); the agent's
        # decisions never read them.
        self.log.append({"step": self.global_step, "memory": list(self.memory), "plan": plan, "raw": raw,
                         "reason": reason, "oracle_progress": getattr(self, "oracle_progress", None),
                         "symbolic_state": getattr(self, "symbolic_state_fn", lambda: None)()})
        self.current = plan[0] if plan else None
        self.idle = self.current is None
        self.steps_in_sg, self.done_count = 0, 0
        self.executor.reset()

    def step(self, obs: Dict, instruction: str) -> np.ndarray:
        if self.current is None and not self.idle:
            self._replan(obs, instruction, "start")
        if self.idle:  # planner declared the task finished: hold still, gripper unchanged
            self.global_step += 1
            return np.array([0, 0, 0, 0, 0, 0, obs["robot_obs"][-1] if obs["robot_obs"][-1] != 0 else 1.0])
        action = self.executor.step(obs, self.current)
        self.steps_in_sg += 1
        self.global_step += 1
        if self.executor.last_done_prob > self.done_threshold and self.steps_in_sg >= self.min_steps:
            self.done_count += 1
        else:
            self.done_count = 0
        if self.done_count >= self.done_patience:
            self.memory.append(self.current)
            self._replan(obs, instruction, "done")
        elif self.steps_in_sg >= self.subgoal_timeout:
            self._replan(obs, instruction, "timeout")
        return action
