"""Diagnose the RLBench keyframe pipeline (Entry 42: both s0 evals ~1% success, ~80% InvalidActionError).

Parts (run in the rlbench env: bash colab/env.sh rlbench -m hvla.tools.diag_rlbench --part ...):
  offline  (GPU, no simulator)
     A. label round trip on the stored TEST keyframe frames: target -> (patch, uv, depth offset) -> decode exactly as
        at inference; fraction of targets outside the front image; distribution of the depth-offset label.
     B. model predictions on stored frames, split by component: pixel error, camera-depth error, 3D error, rotation
        (angle), gripper / ignore-collision accuracy; on TEST frames and on the held-out VAL episodes of the training
        store (same rule as the trainer) + a sample of TRAIN episodes (fit).
  sim      (CoppeliaSim, PerAct protocol)
     C. expert keyframe replay: reset_to_demo, then step the demo's own keyframe poses (C1 exact quaternion, C2 the
        same rotation after the 5-degree Euler binning). Tests the harness + action format + discretisation.
     D. live observation after reset_to_demo vs the stored frame 0 (RGB / depth / camera matrices).
     E. the model's first action on the live observation vs on the stored frame 0, vs the expert's first keyframe.
     Also writes the scene's workspace bounds (the 'outside of workspace' check).
  report   merge -> <out>/report.json + printed summary.
Outputs: results/rlbench/diagnostics/ (relative to HVLA_PROJECT).
"""
import argparse
import glob
import gzip
import io
import json
import os
import pickle
import random
import sys
import time
import traceback

import numpy as np

from hvla import paths

OUT = os.path.join(paths.RESULTS, "rlbench", "diagnostics")
MODELS = {"executor": ("runs/rlbench/executor_s0/ckpt_20000.pt", "subgoal"),
          "flat": ("runs/rlbench/flat_s0/ckpt_20000.pt", "instruction"),
          "executor_r2": ("runs/rlbench/executor_r2_s0/ckpt_20000.pt", "subgoal"),
          "flat_r2": ("runs/rlbench/flat_r2_s0/ckpt_20000.pt", "instruction"),
          "executor_r3": ("runs/rlbench/executor_r3_s0/ckpt_20000.pt", "subgoal"),
          "flat_r3": ("runs/rlbench/flat_r3_s0/ckpt_20000.pt", "instruction"),
          "executor_r4": ("runs/rlbench/executor_r4_s0/ckpt_20000.pt", "subgoal"),
          "flat_r4": ("runs/rlbench/flat_r4_s0/ckpt_20000.pt", "instruction")}


def png(b):
    from PIL import Image
    return np.array(Image.open(io.BytesIO(b)).convert("RGB"))


def quat_angle_deg(q1, q2):
    q1 = np.asarray(q1, float) / np.linalg.norm(q1)
    q2 = np.asarray(q2, float) / np.linalg.norm(q2)
    return float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(q1, q2)), 0, 1))))


def pct(x, qs=(10, 25, 50, 75, 90)):
    x = np.asarray(x, float)
    return {f"p{q}": round(float(np.percentile(x, q)), 4) for q in qs} if len(x) else {}


def label_of(target_xyz, K, E, depth):
    """Same computation as hvla.data.rlbench_dataset.build_store (returns also the unclipped projection)."""
    from hvla.data.rlbench_dataset import GRID, IMG, PATCH
    from hvla.rlbench.geometry import project
    u0, v0, d = project(np.asarray(target_xyz, np.float64)[None], K, E)
    u0, v0, d = float(u0[0]), float(v0[0]), float(d[0])
    u, v = float(np.clip(u0, 0, IMG - 1e-3)), float(np.clip(v0, 0, IMG - 1e-3))
    pu, pv = int(u // PATCH), int(v // PATCH)
    d_obs = float(depth[int(v), int(u)])
    return {"u0": u0, "v0": v0, "u": u, "v": v, "d": d, "d_obs": d_obs, "patch": pv * GRID + pu,
            "uv": [(u - (pu + 0.5) * PATCH) / PATCH, (v - (pv + 0.5) * PATCH) / PATCH], "depth_offset": (d - d_obs) / 0.1}


def decode_label(lab, K, E, depth):
    """Decode a label exactly like KeyframeExecutor.act_arrays decodes a prediction."""
    from hvla.data.rlbench_dataset import GRID, PATCH
    from hvla.rlbench.geometry import unproject
    pu, pv = lab["patch"] % GRID, lab["patch"] // GRID
    u, v = (pu + 0.5 + lab["uv"][0]) * PATCH, (pv + 0.5 + lab["uv"][1]) * PATCH
    d = float(depth[int(np.clip(v, 0, depth.shape[0] - 1)), int(np.clip(u, 0, depth.shape[1] - 1))]) + lab["depth_offset"] * 0.1
    return unproject(u, v, d, K, E)


# ---------------------------------------------------------------------------------------------------------------
def frames_test(max_per_task):
    """Stored TEST keyframe frames (hvla.rlbench.build_dataset output)."""
    rng = random.Random(0)
    for f in sorted(glob.glob(os.path.join(paths.RLBENCH_KEYFRAMES, "test", "*.pkl.gz"))):
        task = os.path.basename(f)[:-7]
        recs = pickle.load(gzip.open(f))
        items = [(r, fr) for r in recs for fr in r["frames"]]
        if max_per_task and len(items) > max_per_task:
            first = [(r, fr) for r, fr in items if fr["t"] == 0]
            rest = [x for x in items if x[1]["t"] != 0]
            items = first + rng.sample(rest, max(0, max_per_task - len(first)))
        for r, fr in items:
            phrases = [p for p, _ in r["breakdown"]]
            yield {"task": task, "episode": r["episode"], "t": fr["t"], "front": png(fr["front_png"]),
                   "wrist": png(fr["wrist_png"]), "depth": fr["front_depth"].astype(np.float64),
                   "K": fr["front_K"].astype(np.float64), "E": fr["front_E"].astype(np.float64),
                   "gripper_pose": fr["proprio"][:7].astype(np.float64), "gripper_open": float(fr["proprio"][7]),
                   "target_pose": fr["target_pose"].astype(np.float64), "target_open": fr["target_open"],
                   "target_coll": fr["target_ignore_coll"], "subgoal": phrases[fr["segment"]],
                   "instruction": r["descriptions"][0]}


def frames_store(split_name, n_eps):
    """Frames from the TRAINING store: held-out val episodes (trainer's rule) or a sample of training episodes."""
    from hvla.data.rlbench_dataset import POS_CENTER, POS_SCALE
    d = os.path.join(paths.RLBENCH_STORE, "train")
    if not os.path.exists(os.path.join(d, ".complete")):
        print("no training store at", d, "- skipping", split_name, flush=True)
        return
    meta = json.load(open(os.path.join(d, "meta.json")))
    a = np.load(os.path.join(d, "arrays.npz"))
    eps = sorted({(m["task"], m["episode"]) for m in meta})
    val = set(random.Random(1234).sample(eps, max(1, len(eps) // 20)))
    pool = sorted(val) if split_name == "val" else sorted(set(eps) - val)
    pick = set(random.Random(7).sample(pool, min(n_eps, len(pool))))
    fo, wo = np.load(os.path.join(d, "front_png_off.npy")), np.load(os.path.join(d, "wrist_png_off.npy"))
    fb = np.memmap(os.path.join(d, "front_png.bin"), dtype=np.uint8, mode="r")
    wb = np.memmap(os.path.join(d, "wrist_png.bin"), dtype=np.uint8, mode="r")
    depth = np.load(os.path.join(d, "depth.npy"), mmap_mode="r")
    for i, m in enumerate(meta):
        if (m["task"], m["episode"]) not in pick:
            continue
        p = a["proprio"][i].astype(np.float64).copy()
        p[:3] = p[:3] * POS_SCALE + POS_CENTER
        yield {"task": m["task"], "episode": m["episode"], "t": m["t"], "front": png(fb[fo[i]:fo[i + 1]].tobytes()),
               "wrist": png(wb[wo[i]:wo[i + 1]].tobytes()), "depth": np.asarray(depth[i], np.float64),
               "K": a["K"][i].astype(np.float64), "E": a["E"][i].astype(np.float64), "gripper_pose": p[:7],
               "gripper_open": float(p[7]), "target_pose": a["target_pose"][i].astype(np.float64),
               "target_open": float(a["open"][i]), "target_coll": float(a["ignore_coll"][i]), "subgoal": m["subgoal"],
               "instruction": m["descriptions"][0]}


def offline(a):
    from hvla.data.rlbench_dataset import bins_to_quat, quat_to_bins
    from hvla.eval.rlbench_eval import KeyframeExecutor
    os.makedirs(OUT, exist_ok=True)
    res = {}
    if a.skip_labels:
        res = json.load(open(os.path.join(OUT, "offline.json")))
    # ---- A: labels only (all test frames)
    A = {"n": 0, "outside_image": 0, "behind_camera": 0, "decode_err_m": [], "abs_depth_offset_m": [],
         "rot_binning_err_deg": [], "first_frame_outside_image": 0, "first_frames": 0}
    per_task_out = {}
    for fr in ([] if a.skip_labels else frames_test(0)):
        lab = label_of(fr["target_pose"][:3], fr["K"], fr["E"], fr["depth"])
        out_img = not (0 <= lab["u0"] < 128 and 0 <= lab["v0"] < 128)
        A["n"] += 1
        A["outside_image"] += int(out_img)
        A["behind_camera"] += int(lab["d"] <= 0)
        A["decode_err_m"].append(float(np.linalg.norm(decode_label(lab, fr["K"], fr["E"], fr["depth"]) - fr["target_pose"][:3])))
        A["abs_depth_offset_m"].append(abs(lab["depth_offset"]) * 0.1)
        A["rot_binning_err_deg"].append(quat_angle_deg(bins_to_quat(quat_to_bins(fr["target_pose"][3:])), fr["target_pose"][3:]))
        if fr["t"] == 0:
            A["first_frames"] += 1
            A["first_frame_outside_image"] += int(out_img)
        t = per_task_out.setdefault(fr["task"], [0, 0])
        t[0] += int(out_img); t[1] += 1
    if not a.skip_labels:
      res["A_labels_test"] = {"n": A["n"], "outside_image_frac": round(A["outside_image"] / A["n"], 4),
                            "behind_camera": A["behind_camera"],
                            "first_frame_outside_image_frac": round(A["first_frame_outside_image"] / max(1, A["first_frames"]), 4),
                            "decode_err_m": pct(A["decode_err_m"]), "decode_err_gt_1cm_frac":
                                round(float(np.mean(np.asarray(A["decode_err_m"]) > 0.01)), 4),
                            "abs_depth_offset_m": pct(A["abs_depth_offset_m"]),
                            "abs_depth_offset_gt_30cm_frac": round(float(np.mean(np.asarray(A["abs_depth_offset_m"]) > 0.3)), 4),
                            "rot_binning_err_deg": pct(A["rot_binning_err_deg"], (50, 90, 99, 100)),
                            "outside_image_by_task": {k: round(v[0] / v[1], 3) for k, v in sorted(per_task_out.items())}}
    print(json.dumps(res.get("A_labels_test"), indent=1), flush=True)
    json.dump(res, open(os.path.join(OUT, "offline.json"), "w"), indent=1)
    # ---- B: model predictions
    for name in a.models.split(","):
        ckpt, text_mode = MODELS[name]
        ex = KeyframeExecutor(os.path.join(paths.PROJECT, ckpt))
        for src_name, gen in (("test", frames_test(a.max_per_task)), ("val", frames_store("val", a.store_eps)),
                              ("train", frames_store("train", a.store_eps))):
            rows = []
            t0 = time.time()
            for fr in gen:
                text = fr["subgoal"] if text_mode == "subgoal" else fr["instruction"]
                act, done, info = ex.act_arrays(fr["front"], fr["wrist"], fr["depth"], fr["gripper_pose"],
                                                fr["gripper_open"], fr["K"], fr["E"], text)
                lab = label_of(fr["target_pose"][:3], fr["K"], fr["E"], fr["depth"])
                rows.append({"task": fr["task"], "t": fr["t"], "xyz": act[:3].tolist(), "tgt": fr["target_pose"][:3].tolist(),
                             "err_m": float(np.linalg.norm(act[:3] - fr["target_pose"][:3])),
                             "px_err": float(np.hypot(info["u"] - lab["u"], info["v"] - lab["v"])),
                             "depth_err_m": info["d"] - lab["d"], "patch_ok": info["patch"] == lab["patch"],
                             "rot_err_deg": quat_angle_deg(act[3:7], fr["target_pose"][3:]),
                             "open_ok": act[7] == fr["target_open"], "coll_ok": act[8] == fr["target_coll"],
                             "tgt_outside_image": not (0 <= lab["u0"] < 128 and 0 <= lab["v0"] < 128)})
            if not rows:
                continue
            np.save(os.path.join(OUT, f"offline_rows_{name}_{src_name}.npy"), np.array(rows, dtype=object))
            res[f"B_{name}_{src_name}"] = summarize_rows(rows)
            res[f"B_{name}_{src_name}"]["seconds"] = round(time.time() - t0)
            print(name, src_name, json.dumps(res[f"B_{name}_{src_name}"]), flush=True)
            json.dump(res, open(os.path.join(OUT, "offline.json"), "w"), indent=1)
        del ex


def summarize_rows(rows, bounds=None):
    def s(rs):
        e = np.array([r["err_m"] for r in rs])
        out = {"n": len(rs), "err_m": pct(e), "err_lt_5cm": round(float(np.mean(e < 0.05)), 3),
               "err_gt_30cm": round(float(np.mean(e > 0.3)), 3),
               "patch_acc": round(float(np.mean([r["patch_ok"] for r in rs])), 3),
               "px_err": pct([r["px_err"] for r in rs], (50, 90)),
               "abs_depth_err_m": pct([abs(r["depth_err_m"]) for r in rs], (50, 90)),
               "rot_err_deg": pct([r["rot_err_deg"] for r in rs], (50, 90)),
               "open_acc": round(float(np.mean([r["open_ok"] for r in rs])), 3),
               "coll_acc": round(float(np.mean([r["coll_ok"] for r in rs])), 3)}
        if bounds:
            lo, hi = np.array(bounds["min"]), np.array(bounds["max"])
            x = np.array([r["xyz"] for r in rs])
            out["pred_outside_workspace"] = round(float(np.mean(~np.all((x > lo) & (x < hi), axis=1))), 3)
            g = np.array([r["tgt"] for r in rs])
            out["target_outside_workspace"] = round(float(np.mean(~np.all((g > lo) & (g < hi), axis=1))), 3)
        return out
    res = s(rows)
    first = [r for r in rows if r["t"] == 0]
    if first:
        res["first_frame"] = s(first)
    inside = [r for r in rows if not r["tgt_outside_image"]]
    if len(inside) != len(rows):
        res["target_inside_image_only"] = s(inside)
    return res


# ---------------------------------------------------------------------------------------------------------------
def sim(a):
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.backend.utils import task_file_to_task_class
    from rlbench.environment import Environment
    from rlbench.observation_config import ObservationConfig
    from PIL import Image

    from hvla.data.rlbench_dataset import bins_to_quat, quat_to_bins
    from hvla.eval.rlbench_eval import PERACT_TASKS, KeyframeExecutor
    from hvla.rlbench.build_dataset import depth_m
    from hvla.rlbench.keyframes import keypoint_discovery

    os.makedirs(OUT, exist_ok=True)
    oc = ObservationConfig()
    oc.set_all(False)
    for cam in (oc.front_camera, oc.wrist_camera):
        cam.rgb = True
        cam.image_size = (128, 128)
    oc.front_camera.depth = True
    oc.front_camera.depth_in_meters = True
    oc.gripper_pose = oc.gripper_open = oc.joint_positions = oc.joint_velocities = True
    oc.task_low_dim_state = True
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()), obs_config=oc,
                      headless=True, dataset_root=a.test_root)
    env.launch()
    sc = env._scene
    bounds = {"min": [sc._workspace_minx, sc._workspace_miny, sc._workspace_minz],
              "max": [sc._workspace_maxx, sc._workspace_maxy, sc._workspace_maxz]}
    json.dump(bounds, open(os.path.join(OUT, "workspace_bounds.json"), "w"))
    print("workspace bounds", bounds, flush=True)
    ex = KeyframeExecutor(os.path.join(paths.PROJECT, MODELS["executor"][0]))
    fout = open(os.path.join(OUT, f"sim.w{a.wid}of{a.nw}.jsonl"), "a")
    tasks = PERACT_TASKS[a.wid::a.nw]
    for task in tasks:
        tenv = env.get_task(task_file_to_task_class(task))
        for ep in range(a.episodes):
            d = os.path.join(a.test_root, task, "all_variations", "episodes", f"episode{ep}")
            low = pickle.load(open(os.path.join(d, "low_dim_obs.pkl"), "rb"))
            kfs = keypoint_discovery(low)
            for variant in ("exact", "binned"):
                rec = {"task": task, "episode": ep, "variant": variant, "n_keyframes": len(kfs)}
                try:
                    tenv.set_variation(-1)
                    demo, = tenv.get_demos(1, live_demos=False, random_selection=False, from_episode_number=ep)
                    tenv.set_variation(demo.variation_number)
                    _, obs = tenv.reset_to_demo(demo)
                    instr = tenv.get_task_descriptions()[0]
                    if variant == "exact":
                        # D: live vs stored frame 0
                        m0 = low[0].misc
                        rgb0 = np.array(Image.open(os.path.join(d, "front_rgb", "0.png")).convert("RGB")).astype(float)
                        dep0 = depth_m(os.path.join(d, "front_depth", "0.png"), m0["front_camera_near"], m0["front_camera_far"]).astype(float)
                        rec["live_vs_stored"] = {
                            "rgb_mean_abs_diff": round(float(np.abs(obs.front_rgb.astype(float) - rgb0).mean()), 3),
                            "rgb_frac_pixels_diff_gt_30": round(float((np.abs(obs.front_rgb.astype(float) - rgb0).max(-1) > 30).mean()), 4),
                            "depth_median_abs_diff_m": round(float(np.median(np.abs(obs.front_depth - dep0))), 5),
                            "K_max_abs_diff": float(np.abs(np.asarray(obs.misc["front_camera_intrinsics"]) - m0["front_camera_intrinsics"]).max()),
                            "E_max_abs_diff": float(np.abs(np.asarray(obs.misc["front_camera_extrinsics"]) - m0["front_camera_extrinsics"]).max()),
                            "gripper_pose_diff_m": float(np.linalg.norm(obs.gripper_pose[:3] - low[0].gripper_pose[:3]))}
                        # E: model's first action (executor, first sub-goal) live vs stored frame 0 vs expert keyframe 1
                        wrist0 = np.array(Image.open(os.path.join(d, "wrist_rgb", "0.png")).convert("RGB"))
                        from hvla.rlbench.subgoals import breakdown
                        try:
                            sg = breakdown(task, pickle.load(open(os.path.join(d, "variation_descriptions.pkl"), "rb"))[0], low, kfs)[0][0]
                        except Exception:  # noqa: BLE001
                            sg = instr
                        act_live, _, inf_live = ex.act_arrays(
                            obs.front_rgb, obs.wrist_rgb, obs.front_depth, obs.gripper_pose, obs.gripper_open,
                            obs.misc["front_camera_intrinsics"], obs.misc["front_camera_extrinsics"], sg)
                        act_st, _, inf_st = ex.act_arrays(rgb0.astype(np.uint8), wrist0, dep0, low[0].gripper_pose,
                                                          low[0].gripper_open, m0["front_camera_intrinsics"],
                                                          m0["front_camera_extrinsics"], sg)
                        tgt = low[kfs[0]].gripper_pose
                        rec["first_action"] = {"subgoal": sg, "live_err_m": float(np.linalg.norm(act_live[:3] - tgt[:3])),
                                               "stored_err_m": float(np.linalg.norm(act_st[:3] - tgt[:3])),
                                               "live_vs_stored_m": float(np.linalg.norm(act_live[:3] - act_st[:3])),
                                               "live_xyz": act_live[:3].round(3).tolist(), "target_xyz": np.round(tgt[:3], 3).tolist(),
                                               "live_info": inf_live, "stored_info": inf_st}
                    # C: expert keyframe replay
                    steps, err, success = 0, None, False
                    for k in kfs:
                        q = np.asarray(low[k].gripper_pose[3:], float)
                        if variant == "binned":
                            q = bins_to_quat(quat_to_bins(q))
                        q = q / np.linalg.norm(q)
                        action = np.concatenate([low[k].gripper_pose[:3], q, [float(low[k].gripper_open),
                                                                             float(low[k].ignore_collisions)]])
                        steps += 1
                        try:
                            obs, reward, term = tenv.step(action)
                        except Exception as e:  # noqa: BLE001
                            err = f"{type(e).__name__}: {str(e)[:100]}"
                            break
                        if reward >= 1.0:
                            success = True
                            break
                    rec.update(success=success, steps=steps, error=err)
                except Exception as e:  # noqa: BLE001
                    rec["crash"] = f"{type(e).__name__}: {str(e)[:200]}"
                    traceback.print_exc()
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                print(json.dumps({k: rec.get(k) for k in ("task", "episode", "variant", "success", "steps", "error")}), flush=True)
    env.shutdown()


def make_env(test_root, render_mode="opengl3"):
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.observation_config import ObservationConfig
    from pyrep.const import RenderMode
    oc = ObservationConfig()
    oc.set_all(False)
    for cam in (oc.front_camera, oc.wrist_camera):
        cam.rgb = True
        cam.image_size = (128, 128)
        cam.render_mode = RenderMode.OPENGL if render_mode == "opengl" else RenderMode.OPENGL3
    oc.front_camera.depth = True
    oc.front_camera.depth_in_meters = True
    oc.gripper_pose = oc.gripper_open = oc.joint_positions = oc.joint_velocities = True
    oc.task_low_dim_state = True
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()), obs_config=oc,
                      headless=True, dataset_root=test_root)
    env.launch()
    return env


def replay(a):
    """Focused expert-replay experiment: object placement after reset_to_demo, collision-flag convention
    (flag at the keyframe vs at keyframe-1 as in PerAct's _get_action), settling after the last keyframe, and where
    the replay diverges from the stored demo (object state after each keyframe)."""
    from PIL import Image
    from rlbench.backend.utils import task_file_to_task_class
    from hvla.rlbench.keyframes import keypoint_discovery
    os.makedirs(OUT, exist_ok=True)
    env = make_env(a.test_root, a.render)
    fout = open(os.path.join(OUT, f"replay_{a.render}.w{a.wid}of{a.nw}.jsonl"), "a")
    tasks = a.tasks.split(",")[a.wid::a.nw]
    for task in tasks:
        tenv = env.get_task(task_file_to_task_class(task))
        for ep in range(a.episodes):
            d = os.path.join(a.test_root, task, "all_variations", "episodes", f"episode{ep}")
            low = pickle.load(open(os.path.join(d, "low_dim_obs.pkl"), "rb"))
            kfs = keypoint_discovery(low)
            for coll_conv in ("at_kf", "kf_minus_1"):
                rec = {"task": task, "episode": ep, "coll": coll_conv, "render": a.render, "kfs": kfs}
                try:
                    tenv.set_variation(-1)
                    demo, = tenv.get_demos(1, live_demos=False, random_selection=False, from_episode_number=ep)
                    tenv.set_variation(demo.variation_number)
                    _, obs = tenv.reset_to_demo(demo)
                    st0 = np.asarray(low[0].task_low_dim_state, float)
                    lv0 = np.asarray(obs.task_low_dim_state, float)
                    rec["placement_max_abs_diff"] = float(np.abs(lv0 - st0).max()) if lv0.shape == st0.shape else f"shape {lv0.shape} vs {st0.shape}"
                    rgb0 = np.array(Image.open(os.path.join(d, "front_rgb", "0.png")).convert("RGB")).astype(float)
                    rec["rgb_frac_diff_gt_30"] = round(float((np.abs(obs.front_rgb.astype(float) - rgb0).max(-1) > 30).mean()), 4)
                    per_kf, success, err = [], False, None
                    for i, k in enumerate(kfs + [kfs[-1]] * a.settle):
                        src = low[max(0, k - 1)] if coll_conv == "kf_minus_1" else low[k]
                        q = np.asarray(low[k].gripper_pose[3:], float)
                        action = np.concatenate([low[k].gripper_pose[:3], q / np.linalg.norm(q),
                                                 [float(low[k].gripper_open), float(src.ignore_collisions)]])
                        try:
                            obs, reward, term = tenv.step(action)
                        except Exception as e:  # noqa: BLE001
                            err = f"step {i}: {type(e).__name__}: {str(e)[:80]}"
                            break
                        if i < len(kfs):
                            sd = np.asarray(low[k].task_low_dim_state, float)
                            ld = np.asarray(obs.task_low_dim_state, float)
                            per_kf.append({"kf": k, "reach_err_m": round(float(np.linalg.norm(obs.gripper_pose[:3] - low[k].gripper_pose[:3])), 4),
                                           "state_diff": round(float(np.abs(ld - sd).max()), 4) if ld.shape == sd.shape else None,
                                           "coll": float(src.ignore_collisions)})
                        if reward >= 1.0:
                            success = True
                            rec["success_at_step"] = i + 1
                            break
                    rec.update(success=success, error=err, per_kf=per_kf)
                except Exception as e:  # noqa: BLE001
                    rec["crash"] = f"{type(e).__name__}: {str(e)[:200]}"
                    traceback.print_exc()
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                print(json.dumps({k: rec.get(k) for k in ("task", "episode", "coll", "placement_max_abs_diff",
                                                          "rgb_frac_diff_gt_30", "success", "success_at_step", "error")}), flush=True)
    env.shutdown()


def report(a):
    res = json.load(open(os.path.join(OUT, "offline.json"))) if os.path.exists(os.path.join(OUT, "offline.json")) else {}
    bpath = os.path.join(OUT, "workspace_bounds.json")
    bounds = json.load(open(bpath)) if os.path.exists(bpath) else None
    for f in sorted(glob.glob(os.path.join(OUT, "offline_rows_*.npy"))):
        key = "B_" + os.path.basename(f)[len("offline_rows_"):-4]
        res[key] = summarize_rows(list(np.load(f, allow_pickle=True)), bounds)
    recs = [json.loads(l) for f in glob.glob(os.path.join(OUT, "sim.w*.jsonl")) for l in open(f) if l.strip()]
    if recs:
        C = {}
        for var in ("exact", "binned"):
            rs = [r for r in recs if r["variant"] == var and "crash" not in r]
            errs = {}
            for r in rs:
                if r.get("error"):
                    errs[r["error"][:70]] = errs.get(r["error"][:70], 0) + 1
            C[var] = {"n": len(rs), "success": round(float(np.mean([r["success"] for r in rs])), 3) if rs else None,
                      "errors": errs, "by_task": {t: round(float(np.mean([r["success"] for r in rs if r["task"] == t])), 2)
                                                 for t in sorted({r["task"] for r in rs})}}
        res["C_expert_replay"] = C
        lv = [r["live_vs_stored"] for r in recs if "live_vs_stored" in r]
        if lv:
            res["D_live_vs_stored"] = {k: pct([x[k] for x in lv], (50, 90, 100)) for k in lv[0]}
        fa = [r["first_action"] for r in recs if "first_action" in r]
        if fa:
            res["E_first_action_executor"] = {k: pct([x[k] for x in fa], (25, 50, 75, 90)) for k in ("live_err_m", "stored_err_m", "live_vs_stored_m")}
        res["crashes"] = [r for r in recs if "crash" in r]
    res["workspace_bounds"] = bounds
    json.dump(res, open(os.path.join(OUT, "report.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["offline", "sim", "replay", "report"], required=True)
    ap.add_argument("--max-per-task", type=int, default=150, help="offline B: test frames per task (0 = all)")
    ap.add_argument("--store-eps", type=int, default=90, help="offline B: episodes from val / train store")
    ap.add_argument("--episodes", type=int, default=2, help="sim: test episodes per task")
    ap.add_argument("--test-root", default=os.path.join(paths.RLBENCH_PERACT, "test"))
    ap.add_argument("--tasks", default="push_buttons,stack_blocks,close_jar,put_money_in_safe,light_bulb_in,insert_onto_square_peg")
    ap.add_argument("--render", default="opengl3", choices=["opengl", "opengl3"])
    ap.add_argument("--settle", type=int, default=3, help="replay: repeat the last keyframe N times")
    ap.add_argument("--models", default="executor,flat", help="offline B: comma list of MODELS keys")
    ap.add_argument("--skip-labels", action="store_true", help="offline: reuse part A from offline.json")
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--nw", type=int, default=1)
    a = ap.parse_args()
    try:
        {"offline": offline, "sim": sim, "replay": replay, "report": report}[a.part](a)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
