"""ALFRED closed-loop evaluation with the official protocol (models/eval/eval_task.py of askforalfred/alfred @ f91f4c0).

Per episode (trajectory x annotation repeat_idx of valid_seen / valid_unseen): the scene is set up exactly as in
Eval.setup_scene (reset -> restore_scene -> init_action -> set_task, dense reward). Then, as in
EvalTask.evaluate: at most max_steps=1000 actions, max_fails=10 failed API calls, non-smooth navigation,
actions + interaction masks go through ThorEnv.va_interact. Success = env.get_goal_satisfied(); goal-condition
success, SPL and path-length weighting use the official formulas; get_metrics() below is the official aggregation
verbatim. Language (D19, both settings reported separately, --lang): 'g' = the planner / flat agent get the goal
(task_desc) only; 's' = goal + the annotation's step-by-step high_descs (hvla.alfred.common.lang_text). The executor
of the hierarchical agent always gets the planner's PDDL sub-goal. RGB only, no simulator metadata used by the agents.
Agents:
  flat          ALFRED executor given the goal; its `done` head (> 0.5) = STOP
  hierarchical  planner (current frame, memory, goal) + executor given the current sub-goal. When `done` fires,
                the sub-goal goes into memory and the planner re-plans (no environment step). The planner's
                [END] (empty plan) = STOP. A sub-goal that runs for --subgoal-timeout steps triggers a re-plan
                without being added to memory (EXPERIMENT_PLAN 2.1); timeout default = 2 x the 99th percentile of
                expert segment lengths in the training store (stats.json). At most --max-planner-calls calls.
Documented deviation: the official code divides by t (steps taken), so an episode that stops at t = 0 raises
ZeroDivisionError and is silently dropped; here it is counted, with t = max(t, 1) (s_spl and pc_spl are 0 anyway
unless conditions were already met at the start).
Per episode we log the stop reason, steps, failures and, for the hierarchical agent, every planner call
(memory, plan, raw text) with the expert PDDL plan, for the plan metrics.
Parallel: --wid/--nw split the episode list; files <out>/episodes.w<i>of<n>.jsonl; finished episodes in any file
are skipped (resumable). --merge writes <out>/summary.json.
Run (Colab): bash colab/alfred_eval.sh --split valid_seen --agent flat --executor <ckpt> --out <dir> [--nw 4]
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

from hvla import paths
from hvla.alfred.common import ACTION_ID, ACTIONS, INTERACT, LANGS, NO_ACTION, SCREEN, expert_plan, lang_text

ALFRED_ROOT = paths.ALFRED_ROOT
sys.path += [ALFRED_ROOT, os.path.join(ALFRED_ROOT, "gen")]
TASK_TYPES = ['pick_and_place_simple', 'pick_clean_then_place_in_recep', 'pick_heat_then_place_in_recep',
              'pick_cool_then_place_in_recep', 'pick_two_obj_and_place', 'look_at_obj_in_light',
              'pick_and_place_with_movable_recep']


class _Args:
    reward_config = os.path.join(ALFRED_ROOT, "models/config/rewards.json")


class ExecutorAgent:
    """hvla.models.alfred_executor for inference: frame -> (action name, 300x300 mask or None, done probability)."""

    def __init__(self, ckpt, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        from hvla.models.alfred_executor import ALFREDExecutor, ALFREDExecutorConfig
        ck = torch.load(ckpt, map_location="cpu")
        self.model = ALFREDExecutor(ALFREDExecutorConfig(**json.loads(ck["config"])))
        self.model.load_state_dict(ck["model"])
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def act(self, frame, text, prev):
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        pv = torch.tensor([prev], device=self.device)
        if str(self.device).startswith("cuda"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.model(x, pv, [text])
        else:
            out = self.model(x, pv, [text])
        out = {k: v.float()[0] for k, v in out.items()}
        action = ACTIONS[int(out["action_logits"].argmax())]
        mask = None
        if action in INTERACT:
            p = torch.sigmoid(out["mask_logits"])
            if float(p.max()) < 0.5:          # nothing confident: use the most likely cell
                p = (p >= p.max()).float()
            up = torch.nn.functional.interpolate(p[None, None], size=(SCREEN, SCREEN), mode="bilinear", align_corners=False)
            mask = (up[0, 0] >= 0.5).cpu().numpy().astype(np.uint8)
        return action, mask, float(torch.sigmoid(out["done_logit"]))


def setup_scene(env, traj):
    """= models/eval/eval.py Eval.setup_scene (reward_type 'dense')."""
    sc = traj["scene"]
    env.reset("FloorPlan%d" % sc["scene_num"])
    env.restore_scene(sc["object_poses"], sc["object_toggles"], sc["dirty_and_empty"])
    env.step(dict(sc["init_action"]))
    env.set_task(traj, _Args(), reward_type="dense")


def run_episode(env, traj, r_idx, ex, planner, a):
    setup_scene(env, traj)
    ann = traj["turk_annotations"]["anns"][r_idx]
    goal = ann["task_desc"]                                # logged as the official goal_instr
    instr = lang_text(goal, ann["high_descs"], a.lang)     # what the planner / flat agent read (D19)
    t, fails, reward, prev, stop = 0, 0, 0.0, NO_ACTION, "max_steps"
    memory, plan, calls, need_plan, sg_steps = [], None, [], planner is not None, 0
    while True:
        if t >= a.max_steps:
            break
        frame = np.uint8(env.last_event.frame)
        if planner is not None:
            if need_plan:
                if sum(1 for c in calls if "plan" in c) >= a.max_planner_calls:
                    stop = "max_planner_calls"; break
                plan, raw = planner.plan_image(instr, frame, memory)
                calls.append({"step": t, "memory": list(memory), "plan": plan, "raw": raw})
                need_plan, sg_steps = False, 0
            if not plan:
                stop = "planner_end"; break
            text = plan[0]
        else:
            text = instr
        action, mask, done_p = ex.act(frame, text, prev)
        if done_p > 0.5:
            if planner is None:
                stop = "stop"; break               # flat: predicted STOP
            memory.append(plan[0]); need_plan = True
            continue
        if planner is not None and sg_steps >= a.subgoal_timeout:
            need_plan = True                       # re-plan; the unfinished sub-goal is not added to memory
            calls.append({"step": t, "timeout": plan[0]})
            continue
        t_success, _, _, err, _ = env.va_interact(action, interact_mask=mask, smooth_nav=False)
        if not t_success:
            fails += 1
            if fails >= a.max_fails:
                stop = "max_fails"; break
        t_reward, _ = env.get_transition_reward()
        reward += t_reward
        t += 1; sg_steps += 1; prev = ACTION_ID[action]
    goal_satisfied = bool(env.get_goal_satisfied())
    pcs = env.get_goal_conditions_met()
    gc = pcs[0] / float(pcs[1])
    plw = len(traj["plan"]["low_actions"])
    tt = max(t, 1)
    s_spl = (1 if goal_satisfied else 0) * min(1., plw / float(tt))
    pc_spl = gc * min(1., plw / float(tt))
    rec = {"trial": traj["task_id"], "type": traj["task_type"], "repeat_idx": int(r_idx), "goal_instr": goal,
           "success": goal_satisfied, "completed_goal_conditions": int(pcs[0]), "total_goal_conditions": int(pcs[1]),
           "goal_condition_success": float(gc), "success_spl": float(s_spl),
           "path_len_weighted_success_spl": float(s_spl * plw), "goal_condition_spl": float(pc_spl),
           "path_len_weighted_goal_condition_spl": float(pc_spl * plw), "path_len_weight": int(plw),
           "reward": float(reward), "steps": t, "fails": fails, "stop_reason": stop, "lang": a.lang}
    if planner is not None:
        rec["planner_calls"] = calls
        rec["expert_plan"] = expert_plan(traj["plan"]["high_pddl"])
    return rec


def episodes(split):
    out = []
    for p in sorted(glob.glob(os.path.join(paths.ALFRED_JSON, split, "*", "*", "traj_data.json"))):
        n = len(json.load(open(p))["turk_annotations"]["anns"])
        out += [(p, r) for r in range(n)]
    return out


def load_records(out):
    recs = {}
    for p in sorted(glob.glob(os.path.join(out, "episodes*.jsonl"))):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                recs[(r["trial"], r["repeat_idx"])] = r
    return list(recs.values())


def default_timeout():
    for d in (os.path.join(paths.FAST, "data", "alfred", "store", "train"), os.path.join(paths.DATA, "alfred", "store", "train")):
        f = os.path.join(d, "stats.json")
        if os.path.exists(f):
            return int(round(2 * json.load(open(f))["segment_len"]["p99"]))
    raise FileNotFoundError("ALFRED store stats.json not found; pass --subgoal-timeout")


def done_keys(out, lang):
    return {(r["trial"], r["repeat_idx"]) for r in load_records(out) if r.get("lang", "g") == lang}


def run(a):
    from hvla.alfred.common import make_env
    os.makedirs(a.out, exist_ok=True)
    done = done_keys(a.out, a.lang)
    all_eps = episodes(a.split)
    if a.limit:                                   # smoke tests only (never used for reported results)
        all_eps = all_eps[:a.limit]
    task_ids = {p: json.load(open(p))["task_id"] for p, _ in set((p, 0) for p, _ in all_eps)}
    undone = [(p, r) for p, r in all_eps if (task_ids[p], r) not in done]
    primary = undone[a.wid::a.nw]
    primary_set = set(primary)
    steal = [er for er in reversed(undone) if er not in primary_set][a.wid::a.nw]
    eps = primary + steal
    if not eps:
        return
    fout = open(os.path.join(a.out, f"episodes.w{a.wid}of{a.nw}.jsonl"), "a")
    device = getattr(a, "device", None)
    ex = ExecutorAgent(a.executor, device=device)
    planner = None
    if a.agent == "hierarchical":
        from hvla.eval.calvin_planner_agent import load_planner
        planner = load_planner(a.planner, device=device)
        if a.subgoal_timeout is None:
            a.subgoal_timeout = default_timeout()
        print(f"sub-goal timeout {a.subgoal_timeout} steps", flush=True)
    env = make_env()
    for p, r in eps:
        if (task_ids[p], r) in done_keys(a.out, a.lang):
            continue
        traj = json.load(open(p))
        t0 = time.time()
        try:
            rec = run_episode(env, traj, r, ex, planner, a)
        except Exception as e:  # noqa: BLE001 - THOR crash: restart it; the episode is retried on the next run
            print(f"ERROR {traj['task_id']} r{r}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            try:
                env.stop()
            except Exception:  # noqa: BLE001
                pass
            env = make_env()
            continue
        rec.update({"split": a.split, "seconds": round(time.time() - t0, 1)})
        if planner is not None:
            rec["subgoal_timeout"] = a.subgoal_timeout
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        print(f"{traj['task_id']} r{r}: success={rec['success']} gc={rec['goal_condition_success']:.2f} "
              f"steps={rec['steps']} stop={rec['stop_reason']} {rec['seconds']}s", flush=True)
    env.stop()


def get_metrics(successes, failures):
    """models/eval/eval_task.py EvalTask.get_metrics, verbatim (formatting aside)."""
    num_successes, num_failures = len(successes), len(failures)
    num_evals = len(successes) + len(failures)
    total_path_len_weight = sum([entry['path_len_weight'] for entry in successes]) + \
        sum([entry['path_len_weight'] for entry in failures])
    completed_goal_conditions = sum([entry['completed_goal_conditions'] for entry in successes]) + \
        sum([entry['completed_goal_conditions'] for entry in failures])
    total_goal_conditions = sum([entry['total_goal_conditions'] for entry in successes]) + \
        sum([entry['total_goal_conditions'] for entry in failures])
    sr = float(num_successes) / num_evals
    pc = completed_goal_conditions / float(total_goal_conditions)
    plw_sr = (float(sum([entry['path_len_weighted_success_spl'] for entry in successes]) +
                    sum([entry['path_len_weighted_success_spl'] for entry in failures])) /
              total_path_len_weight)
    plw_pc = (float(sum([entry['path_len_weighted_goal_condition_spl'] for entry in successes]) +
                    sum([entry['path_len_weighted_goal_condition_spl'] for entry in failures])) /
              total_path_len_weight)
    res = dict()
    res['success'] = {'num_successes': num_successes, 'num_evals': num_evals, 'success_rate': sr}
    res['goal_condition_success'] = {'completed_goal_conditions': completed_goal_conditions,
                                     'total_goal_conditions': total_goal_conditions,
                                     'goal_condition_success_rate': pc}
    res['path_length_weighted_success_rate'] = plw_sr
    res['path_length_weighted_goal_condition_success_rate'] = plw_pc
    return res


def merge(a):
    recs = [r for r in load_records(a.out) if r.get("lang", "g") == a.lang]      # never mix D19 settings
    n_expected = len(episodes(a.split))
    summ = {"agent": a.agent, "split": a.split, "lang": a.lang,
            "language": {"g": "goal-only (g)", "s": "step-by-step (s)"}[a.lang], "n_episodes": len(recs),
            "n_expected": n_expected, "complete": len(recs) == n_expected}
    if recs:
        S = [r for r in recs if r["success"]]
        F = [r for r in recs if not r["success"]]
        summ["all"] = get_metrics(S, F)
        summ["per_type"] = {tt: get_metrics([r for r in S if r["type"] == tt], [r for r in F if r["type"] == tt])
                            for tt in TASK_TYPES if any(r["type"] == tt for r in recs)}
        rng = np.random.default_rng(0)
        succ = np.array([float(r["success"]) for r in recs])
        bs = [succ[rng.integers(0, len(succ), len(succ))].mean() for _ in range(2000)]
        summ["success_rate_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        summ["stop_reasons"] = {k: sum(1 for r in recs if r["stop_reason"] == k) for k in sorted({r["stop_reason"] for r in recs})}
        summ["mean_steps"] = float(np.mean([r["steps"] for r in recs]))
        if a.agent == "hierarchical":
            first = [r["planner_calls"][0]["plan"] == r["expert_plan"] for r in recs
                     if r.get("planner_calls") and "plan" in r["planner_calls"][0]]
            summ["initial_plan_exact"] = float(np.mean(first)) if first else None
            summ["mean_planner_calls"] = float(np.mean([sum(1 for c in r["planner_calls"] if "plan" in c) for r in recs]))
    out_file = "summary.json" if summ["complete"] else "summary.partial.json"
    json.dump(summ, open(os.path.join(a.out, out_file), "w"), indent=2)
    head = {k: summ.get(k) for k in ("split", "agent", "n_episodes", "n_expected", "complete")}
    if recs:
        head.update(SR=summ["all"]["success"]["success_rate"],
                    GC=summ["all"]["goal_condition_success"]["goal_condition_success_rate"])
    print(json.dumps(head))
    if not summ["complete"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["flat", "hierarchical"], required=True)
    ap.add_argument("--split", choices=["valid_seen", "valid_unseen"], required=True)
    ap.add_argument("--executor", required=True)
    ap.add_argument("--planner", default=None)
    ap.add_argument("--lang", default="g", choices=LANGS, help="D19 language setting of the planner / flat agent")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--max-fails", type=int, default=10)
    ap.add_argument("--subgoal-timeout", type=int, default=None)
    ap.add_argument("--max-planner-calls", type=int, default=50)
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--nw", type=int, default=1)
    ap.add_argument("--device", default=None, help="Device to run on (cuda or cpu; default auto-detect)")
    ap.add_argument("--limit", type=int, default=0, help="evaluate at most N episodes (smoke tests; summary stays incomplete)")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge(a)
        return
    rc = 0
    try:
        run(a)
    except Exception:  # noqa: BLE001 - THOR teardown may hang the interpreter
        traceback.print_exc()
        rc = 1
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()
