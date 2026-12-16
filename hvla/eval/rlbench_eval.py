"""RLBench (PerAct-18) closed-loop evaluation following PerAct's protocol (peract/eval.py + helpers/custom_rlbench_env.py).

Per task: MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()) action mode; for each test episode i
(PerAct's fixed test split on the SSD): set_variation(-1); get_demos(1, live_demos=False,
from_episode_number=i); set_variation(demo.variation_number); descriptions, obs = reset_to_demo(demo); instruction =
descriptions[0]; at most 25 keyframe actions; success = reward 1. Cameras render with RenderMode.OPENGL, as in
PerAct's data generation (--renderer=opengl) and eval (helpers/utils.create_obs_config).
Protocol v2 (Entry 42) fixed two harness bugs of v1: (1) the fork's default OPENGL3 renderer (shadows) was used, so
every frame differed from the training data; (2) the instruction came from get_task_descriptions(), which in the fork
calls task.init_episode() AGAIN after reset_to_demo, re-drawing colours/targets and the success conditions (the stored
test episode was no longer the one evaluated; even expert replays then failed on colour/target-randomised tasks). A motion-planning / IK /
invalid-action exception ends the episode as a failure (as in PerAct's CustomRLBenchEnv). Action vector (fork):
[xyz(3), quaternion xyzw(4), gripper_open(1), ignore_collisions(1)].

Agents:
  flat          RLBench executor fed the episode instruction (single-module baseline)
  hierarchical  planner (front image, memory) + executor fed the current sub-goal; after a keyframe whose
                `done` probability > 0.5 the sub-goal is added to memory and the planner re-plans
  expert        harness check, not a method: replays the stored test demo's own keyframes (pose, gripper, and the
                ignore-collisions flag of the step before the keyframe, as in PerAct's _get_action), then repeats the
                last keyframe; its success rate is the ceiling this harness allows
Plan metrics (hierarchical): each planner call is logged together with the test episode's expert breakdown
(hvla.rlbench.subgoals applied to the stored test demo).
Parallel: --wid/--nw split the task list; worker files <out>/episodes.w<i>of<n>.jsonl; finished episodes in any
episodes*.jsonl are skipped (resumable). --merge writes <out>/summary.json (per-task success, mean over tasks).
Run (WSL rlbench_peract): bash scripts/wsl_rlbench_env.sh -m hvla.eval.rlbench_eval --agent flat --executor <ckpt> --out <dir>
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

from hvla import paths

PROTOCOL = 2   # v1 (before Entry 42) had two harness bugs; see the module docstring
# RLBench's workspace check (scene._workspace_min/max*, measured by hvla.tools.diag_rlbench; the same table for every
# PerAct task): x, y within the table +-0.2 m, z from the table surface to +1 m
WORKSPACE_MIN = np.array([-0.275, -0.655, 0.752])
WORKSPACE_MAX = np.array([0.775, 0.655, 1.752])
PERACT_TASKS = ["close_jar", "insert_onto_square_peg", "light_bulb_in", "meat_off_grill", "open_drawer", "place_cups",
                "place_shape_in_shape_sorter", "place_wine_at_rack_location", "push_buttons", "put_groceries_in_cupboard",
                "put_item_in_drawer", "put_money_in_safe", "reach_and_drag", "slide_block_to_color_target", "stack_blocks",
                "stack_cups", "sweep_to_dustpan_of_size", "turn_tap"]


class KeyframeExecutor:
    """Wraps hvla.models.rlbench_executor for inference: obs -> 9-D keyframe action + done probability."""

    def __init__(self, ckpt, device=None):
        from hvla.models.rlbench_executor import RLBenchExecutor, RLBenchExecutorConfig
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt, map_location="cpu")
        self.model = RLBenchExecutor(RLBenchExecutorConfig(**json.loads(ck["config"])))
        self.model.load_state_dict(ck["model"])
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def act(self, obs, text):
        m = obs.misc
        action, done, _ = self.act_arrays(obs.front_rgb, obs.wrist_rgb, obs.front_depth, obs.gripper_pose,
                                          obs.gripper_open, m["front_camera_intrinsics"], m["front_camera_extrinsics"],
                                          text)
        return action, done

    @torch.no_grad()
    def act_arrays(self, front_rgb, wrist_rgb, front_depth, gripper_pose, gripper_open, K, E, text):
        """Array-level inference (shared by the closed-loop eval and hvla.tools.diag_rlbench).
        front_depth in metres. Returns (9-D action, done probability, decoding details)."""
        from hvla.data.rlbench_dataset import GRID, PATCH, POS_CENTER, POS_SCALE, bins_to_quat
        from hvla.rlbench.geometry import unproject
        f = torch.from_numpy(np.ascontiguousarray(front_rgb)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        w = torch.from_numpy(np.ascontiguousarray(wrist_rgb)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        p = np.concatenate([gripper_pose, [gripper_open]]).astype(np.float32)
        p[:3] = (p[:3] - POS_CENTER) / POS_SCALE
        pr = torch.from_numpy(p)[None].to(self.device)
        cfg = self.model.cfg
        depth = np.asarray(front_depth, np.float64)
        K, E = np.asarray(K, np.float64), np.asarray(E, np.float64)
        xyz_in = None
        if getattr(cfg, "xyz_input", False):
            from hvla.models.rlbench_executor import front_xyz
            xyz_in = front_xyz(torch.from_numpy(depth)[None].float().to(self.device),
                               torch.from_numpy(K)[None].double().to(self.device),
                               torch.from_numpy(E)[None].double().to(self.device))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            out_t = self.model(f, w, pr, [text], xyz=xyz_in)
        out = {k: v.float()[0].cpu().numpy() for k, v in out_t.items() if not k.startswith("_")}

        def decode(patch):
            pu, pv = patch % GRID, patch // GRID
            du, dv = out["uv_offset"][patch]
            u, v = (pu + 0.5 + du) * PATCH, (pv + 0.5 + dv) * PATCH
            if getattr(cfg, "depth_ref", "pixel") == "patch_center":         # r3/r4: centre pixel of the patch
                d_obs = float(depth[pv * PATCH + PATCH // 2, pu * PATCH + PATCH // 2])
            else:                                                             # r1, r2: the continuous pixel
                d_obs = float(depth[int(np.clip(v, 0, depth.shape[0] - 1)), int(np.clip(u, 0, depth.shape[1] - 1))])
            d = d_obs + float(out["depth_offset"][patch]) * 0.1
            return unproject(u, v, d, K, E), u, v, d_obs, d

        order = np.argsort(-out["heat_logits"])
        patch = int(order[0])
        xyz, u, v, d_obs, d = decode(patch)
        n_skipped = 0
        if getattr(cfg, "decode_in_workspace", False):
            # r4: the best-scoring patch whose 3D point lies inside the robot's workspace (RLBench's own
            # 'outside of workspace' check, shrunk by 1 cm), as PerAct's bounded voxel grid does by construction
            for cand in order[:64]:
                c_xyz = decode(int(cand))
                if np.all(c_xyz[0] > WORKSPACE_MIN + 0.01) and np.all(c_xyz[0] < WORKSPACE_MAX - 0.01):
                    patch = int(cand)
                    xyz, u, v, d_obs, d = c_xyz
                    break
                n_skipped += 1
        if getattr(cfg, "patch_cond_heads", False) and patch != int(order[0]):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
                ch = self.model.cond_heads(out_t, torch.tensor([patch], device=self.device))
            out.update({k: v.float()[0].cpu().numpy() for k, v in ch.items()})
        rot_bins = out["rot_logits"].argmax(-1)
        quat = bins_to_quat(rot_bins)
        grip = 1.0 if out["grip_logits"][0] > 0 else 0.0
        coll = 1.0 if out["grip_logits"][1] > 0 else 0.0
        done = float(1 / (1 + np.exp(-out["done_logit"])))
        info = {"patch": patch, "u": float(u), "v": float(v), "d_obs": d_obs, "d": d, "rot_bins": rot_bins.tolist(),
                "depth_offset": float(out["depth_offset"][patch]), "ws_skipped": n_skipped}
        return np.concatenate([xyz, quat, [grip, coll]]), done, info


def expert_keyframe_actions(test_root, task, ep):
    """Keyframe actions of stored test episode `ep` (the `expert` harness check)."""
    import pickle
    from hvla.rlbench.keyframes import keypoint_discovery
    d = os.path.join(test_root, task, "all_variations", "episodes", f"episode{ep}")
    low = pickle.load(open(os.path.join(d, "low_dim_obs.pkl"), "rb"))
    acts = []
    for k in keypoint_discovery(low):
        q = np.asarray(low[k].gripper_pose[3:], float)
        acts.append(np.concatenate([low[k].gripper_pose[:3], q / np.linalg.norm(q),
                                    [float(low[k].gripper_open), float(low[max(0, k - 1)].ignore_collisions)]]))
    return acts


def expert_breakdown(test_root, task, ep):
    """Expert breakdown of stored test episode `ep` (same templates as training)."""
    import pickle
    from hvla.rlbench.keyframes import keypoint_discovery
    from hvla.rlbench.subgoals import BreakdownMismatch, breakdown
    d = os.path.join(test_root, task, "all_variations", "episodes", f"episode{ep}")
    demo = pickle.load(open(os.path.join(d, "low_dim_obs.pkl"), "rb"))
    desc = pickle.load(open(os.path.join(d, "variation_descriptions.pkl"), "rb"))[0]
    try:
        return [p for p, _ in breakdown(task, desc, demo, keypoint_discovery(demo))]
    except BreakdownMismatch:
        return None


def run(a):
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.backend.utils import task_file_to_task_class
    from rlbench.environment import Environment
    from rlbench.observation_config import ObservationConfig
    from pyrep.const import RenderMode

    oc = ObservationConfig()
    oc.set_all(False)
    for cam in (oc.front_camera, oc.wrist_camera):
        cam.rgb = True
        cam.image_size = (128, 128)
        cam.render_mode = RenderMode.OPENGL           # PerAct's renderer (data + eval); the fork's default is OPENGL3
    oc.front_camera.depth = True
    oc.front_camera.depth_in_meters = True
    oc.gripper_pose = oc.gripper_open = oc.joint_positions = oc.joint_velocities = True
    oc.task_low_dim_state = True
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()), obs_config=oc,
                      headless=True, dataset_root=a.test_root)
    env.launch()
    ex = KeyframeExecutor(a.executor) if a.agent != "expert" else None
    planner = None
    if a.agent == "hierarchical":
        from hvla.eval.calvin_planner_agent import load_planner
        planner = load_planner(a.planner)
    os.makedirs(a.out, exist_ok=True)
    # parallel workers split the TASKS (--wid/--nw); each writes its own file; finished episodes in any file are skipped
    out_path = os.path.join(a.out, f"episodes.w{a.wid}of{a.nw}.jsonl")
    done_keys = {(r["task"], r["episode"]) for r in load_episodes(a.out) if r.get("protocol") == PROTOCOL}
    fout = open(out_path, "a")
    tasks = (PERACT_TASKS if a.tasks == "all" else a.tasks.split(","))[a.wid::a.nw]
    for task in tasks:
        tenv = env.get_task(task_file_to_task_class(task))
        for ep in range(a.episodes):
            if (task, ep) in done_keys:
                continue
            tenv.set_variation(-1)
            demo, = tenv.get_demos(1, live_demos=False, random_selection=False, from_episode_number=ep)
            tenv.set_variation(demo.variation_number)
            descs, obs = tenv.reset_to_demo(demo)
            instr = descs[0]          # NOT get_task_descriptions(): it re-runs init_episode (protocol v1 bug)
            memory, calls, plan, success, err, t0 = [], [], None, False, None, time.time()
            steps = 0
            expert_actions = expert_keyframe_actions(a.test_root, task, ep) if a.agent == "expert" else None
            if planner is not None:
                plan, raw = planner.plan_image(instr, obs.front_rgb, memory)
                calls.append({"step": 0, "memory": [], "plan": plan, "raw": raw})
            for steps in range(1, a.episode_length + 1):
                if planner is not None and not plan:
                    break                                          # planner declares the task finished
                if expert_actions is not None:
                    action, done_p = expert_actions[min(steps, len(expert_actions)) - 1], 0.0
                else:
                    text = plan[0] if planner is not None else instr
                    action, done_p = ex.act(obs, text)
                try:
                    obs, reward, terminate = tenv.step(action)
                except Exception as e:                             # IK / path planning / invalid action
                    err = f"{type(e).__name__}: {str(e)[:120]}"
                    break
                if reward >= 1.0:
                    success = True
                    break
                if terminate:
                    break
                if planner is not None and done_p > 0.5:
                    memory.append(plan[0])
                    plan, raw = planner.plan_image(instr, obs.front_rgb, memory)
                    calls.append({"step": steps, "memory": list(memory), "plan": plan, "raw": raw})
            rec = {"task": task, "episode": ep, "variation": int(demo.variation_number), "instruction": instr,
                   "success": success, "steps": steps, "error": err, "seconds": round(time.time() - t0, 1),
                   "protocol": PROTOCOL}
            if planner is not None:
                rec["planner_calls"] = calls
                rec["expert_breakdown"] = expert_breakdown(a.test_root, task, ep)
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            print(f"{task} ep{ep}: success={success} steps={steps} err={err}", flush=True)
    env.shutdown()


def load_episodes(out):
    import glob
    recs = {}
    for p in sorted(glob.glob(os.path.join(out, "episodes*.jsonl"))):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                recs[(r["task"], r["episode"])] = r
    return list(recs.values())


def merge(a):
    """summary.json: per-task success over its test episodes and the mean over tasks (PerAct's reported metric)."""
    recs = load_episodes(a.out)
    tasks = PERACT_TASKS if a.tasks == "all" else a.tasks.split(",")
    per = {t: [r["success"] for r in recs if r["task"] == t] for t in tasks}
    recs = [r for r in recs if r.get("protocol") == PROTOCOL]       # never mix protocol versions
    summ = {"agent": a.agent, "protocol": PROTOCOL, "n_episodes": len(recs),
            "success_mean_over_tasks": round(float(np.mean([np.mean(v) for v in per.values() if v])), 4) if recs else None,
            "per_task": {t: {"n": len(v), "success": round(float(np.mean(v)), 4) if v else None} for t, v in per.items()},
            "errors": sum(1 for r in recs if r.get("error")),
            "complete": all(len(v) == a.episodes for v in per.values())}
    if a.agent == "hierarchical":
        summ["episodes_with_expert_breakdown"] = sum(1 for r in recs if r.get("expert_breakdown"))
    out_file = "summary.json" if summ["complete"] else "summary.partial.json"
    json.dump(summ, open(os.path.join(a.out, out_file), "w"), indent=2)
    print(json.dumps({k: summ[k] for k in ("n_episodes", "success_mean_over_tasks", "errors", "complete")}))
    if not summ["complete"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["flat", "hierarchical", "expert"], required=True)
    ap.add_argument("--executor", default="none")
    ap.add_argument("--planner", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--episodes", type=int, default=25)
    ap.add_argument("--episode-length", type=int, default=25)
    ap.add_argument("--test-root", default=os.path.join(paths.RLBENCH_PERACT, "test"))
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--nw", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="only aggregate existing episode files into summary.json")
    a = ap.parse_args()
    if a.merge:
        merge(a)
        return
    rc = 0
    try:
        run(a)
    except Exception:  # noqa: BLE001 - CoppeliaSim may hang the interpreter after a crash
        traceback.print_exc()
        rc = 1
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()
