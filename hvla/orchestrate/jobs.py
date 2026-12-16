"""Job registry, in breadth-first order (PI decision D10), for BOTH platforms (laptop and Google Colab, D12/D13).
Re-read by the runner every cycle, so new jobs can be appended while it runs.

Each job: name, resource, cmd, deps (job names), done (callable: True when the job's final artefact exists).
The runner never re-runs a done job, and a dependency counts as satisfied when its artefact exists (file-based),
so two Colab sessions (e.g. an L4 GPU session and a cheap CPU session) can share the registry. Every command
is itself resumable (trainers resume from checkpoints; evaluation skips finished chains; downloads resume).

Resources: gpu = training; cpu = simulator evaluation (laptop: also data prep); prep = data preparation (Colab);
net = downloads.
Recommended Colab split: GPU session runs `--resources gpu,cpu` (evaluations use the CPU cores that training
leaves idle, at no extra CU cost); a CPU session runs `--resources net`.

Memory budget on the laptop (16 GB host, WSL 7.7 GB; RESEARCH_LOG Entry 24): 3 DataLoader workers, CALVIN eval
2 processes x 4 envs. On Colab (L4 runtime: 12 vCPU, 57 GB) CALVIN evaluation uses 4 processes x 4 envs (Entry 31).
Workers / processes only affect speed, not results (chains are evaluated independently).

Budget rule: models within a split see the same number of action-labelled frames as the executor
(D->D: 40k steps x 64; ABC->D: 60k steps x 64). RT-1 predicts 6 frames per sequence at 16
sequences/step, so it gets 27k (D) / 40k (ABC) steps. Planner: 3 epochs of its chain data.
"""
import json
import os

from hvla import paths

ROOT = paths.PROJECT
COLAB = paths.PLATFORM == "colab"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPLITS = {"D": {"split": "task_D_D", "exec_steps": 40000, "rt1_steps": 27000},
          "ABC": {"split": "task_ABC_D", "exec_steps": 60000, "rt1_steps": 40000}}
PERACT_TASKS = ["close_jar", "insert_onto_square_peg", "light_bulb_in", "meat_off_grill", "open_drawer", "place_cups",
                "place_shape_in_shape_sorter", "place_wine_at_rack_location", "push_buttons", "put_groceries_in_cupboard",
                "put_item_in_drawer", "put_money_in_safe", "reach_and_drag", "slide_block_to_color_target", "stack_blocks",
                "stack_cups", "sweep_to_dustpan_of_size", "turn_tap"]


def py(env, *args):
    """Command running `python <args>` in the right environment for the platform.
    env: train (PyTorch training env) | calvin | rlbench | alfred (simulator envs, py3.8)."""
    if COLAB:
        if env == "train":
            return ["python3", *args]
        return ["bash", f"{REPO}/colab/env.sh", env, *args]
    if env == "train":
        return [f"{ROOT}/.venv/Scripts/python.exe", *args]
    launcher = {"calvin": "wsl_calvin_env.sh", "rlbench": "wsl_rlbench_env.sh", "alfred": "wsl_alfred_env.sh"}[env]
    return ["wsl", "-d", "Ubuntu", "--", "bash", f"/mnt/d/VLA-/scripts/{launcher}", *args]


def calvin_eval_cmd(*args):
    if COLAB:
        return ["bash", f"{REPO}/colab/calvin_vec_eval.sh", *args]
    return ["wsl", "-d", "Ubuntu", "--", "bash", "/mnt/d/VLA-/scripts/calvin_vec_eval.sh", *args]


def exists(path):
    return lambda: os.path.exists(os.path.join(ROOT, path) if not os.path.isabs(path) else path)


def eval_complete(out, n):
    def f():
        p = os.path.join(ROOT, out, "summary.json")
        if not os.path.exists(p):
            return False
        s = json.load(open(p))
        return bool(s.get("complete")) and s.get("n_chains") == n
    return f


# ----------------------------------------------------------------------------- data (Colab: straight into Drive)
def data_jobs():
    jobs = []
    for tag, c in SPLITS.items():
        sp = c["split"]
        jobs.append(dict(name=f"fetch_calvin_{tag}", resource="net", deps=[],
                         done=exists(os.path.join(paths.CALVIN_FETCH_STATE, f"{sp}.complete")),
                         cmd=py("train", "-m", "hvla.data.calvin_fetch", "--split", sp, "--workers", "8")))
    flags = [os.path.join(paths.RLBENCH_FETCH_STATE, f"{sp}_{t}.done") for sp in ("test", "train") for t in PERACT_TASKS]
    jobs.append(dict(name="download_peract_rlbench18", resource="net", deps=[],
                     done=lambda: all(os.path.exists(f) for f in flags),
                     cmd=py("train", f"{REPO}/scripts/fetch_peract_rlbench.py")))
    jobs.append(dict(name="download_alfred_json", resource="net", deps=[],
                     done=exists(os.path.join(paths.ALFRED_JSON, "valid_unseen")),
                     cmd=["bash", f"{REPO}/colab/download_alfred_json.sh"] if COLAB else ["cmd", "/c", "echo already downloaded"]))
    return jobs


def calvin_full_downloads():
    """Decision D15: full CALVIN split zips into Drive (archive only; their use in training is not yet approved)."""
    if not COLAB:
        return []
    return [dict(name=f"download_calvin_full_{s}", resource="net", deps=[],
                 done=exists(os.path.join(paths.ARCHIVE, "calvin_full", f"{s}.zip.complete")),
                 cmd=["bash", f"{REPO}/colab/download_calvin_full.sh", s]) for s in ("task_D_D", "task_ABC_D")]


def rlbench_prep():
    def built(split):
        def f():
            m = os.path.join(paths.RLBENCH_KEYFRAMES, split, "manifest.json")
            return os.path.exists(m) and all(t in json.load(open(m)) for t in PERACT_TASKS)
        return f
    # own "prep" slot on Colab (12 vCPU / 57 GB on the L4 runtime), so it runs next to CALVIN evaluation; on the laptop it
    # shares the "cpu" slot (WSL memory budget, Entry 24)
    return [dict(name=f"prep_rlbench_{sp}", resource="prep" if COLAB else "cpu",
                 deps=["download_peract_rlbench18"],
                 done=built(sp),
                 cmd=(["bash", f"{REPO}/colab/prep_rlbench.sh", sp]
                      if COLAB else py("rlbench", "-m", "hvla.rlbench.build_dataset", "--split", sp))) for sp in ("test", "train")]


# ----------------------------------------------------------------------------- CALVIN main comparison
def calvin_main(tag, seed=0, n_chains=1000):
    """Main comparison on one CALVIN split: hierarchical vs flat single-module baselines (D10 stage 1)."""
    c = SPLITS[tag]
    sp, es, rs = c["split"], c["exec_steps"], c["rt1_steps"]
    r = "runs/calvin"
    ex, pl, fl, rt = (f"{r}/executor_{tag}_s{seed}", f"{r}/planner_full_{tag}_s{seed}",
                      f"{r}/flat_{tag}_s{seed}", f"{r}/rt1_{tag}_s{seed}")
    data_dep = [f"stage_calvin_{tag}"]
    staged = os.path.join(paths.CALVIN_SHARDS, sp, ".staged")
    jobs = [
        # copy the fetched shards from Drive to this session's local SSD (Colab); on the laptop the hot copy exists
        dict(name=f"stage_calvin_{tag}", resource="gpu", session_local=True, deps=[f"fetch_calvin_{tag}"], done=lambda: os.path.exists(staged),
             cmd=["bash", f"{REPO}/colab/stage_fast.sh", sp] if COLAB else ["cmd", "/c", "echo hot copy exists"]),
        dict(name=f"train_executor_{tag}_s{seed}", resource="gpu", deps=data_dep, done=exists(f"{ex}/ckpt_{es}.pt"),
             cmd=py("train", "-m", "hvla.train.train_executor", "--split", sp, "--seed", str(seed), "--steps", str(es),
                    "--workers", "3", "--out", ex)),
        dict(name=f"train_planner_full_{tag}_s{seed}", resource="gpu", deps=data_dep, done=exists(f"{pl}/ckpt_last.pt"),
             cmd=py("train", "-m", "hvla.train.train_planner", "--split", sp, "--seed", str(seed), "--out", pl)),
        dict(name=f"train_flat_{tag}_s{seed}", resource="gpu", deps=data_dep, done=exists(f"{fl}/ckpt_{es}.pt"),
             cmd=py("train", "-m", "hvla.train.train_executor", "--split", sp, "--seed", str(seed), "--steps", str(es),
                    "--text-mode", "compound", "--workers", "3", "--out", fl)),
        dict(name=f"train_rt1_{tag}_s{seed}", resource="gpu", deps=data_dep, done=exists(f"{rt}/ckpt_{rs}.pt"),
             cmd=py("train", "-m", "hvla.train.train_rt1", "--split", sp, "--seed", str(seed), "--steps", str(rs),
                    "--batch-windows", "4", "--accum", "2", "--workers", "3", "--out", rt)),
    ]
    res = f"results/calvin/{tag}"
    # priority: P2 (the proposal's multi-step test) before P1; the extra executor-raw row last
    evals = [  # (name, protocol, agent, checkpoint(s), deps)
        ("hierarchical", "P2", "hierarchical", [f"{ex}/ckpt_{es}.pt", f"{pl}/ckpt_last.pt"],
         [f"train_planner_full_{tag}_s{seed}", f"train_executor_{tag}_s{seed}"]),
        ("flat", "P2", "executor", [f"{fl}/ckpt_{es}.pt"], [f"train_flat_{tag}_s{seed}"]),
        ("rt1", "P2", "rt1", [f"{rt}/ckpt_{rs}.pt"], [f"train_rt1_{tag}_s{seed}"]),
        ("hierarchical", "P1", "hierarchical", [f"{ex}/ckpt_{es}.pt", f"{pl}/ckpt_last.pt"],
         [f"train_planner_full_{tag}_s{seed}", f"train_executor_{tag}_s{seed}"]),
        ("flat", "P1", "executor", [f"{fl}/ckpt_{es}.pt"], [f"train_flat_{tag}_s{seed}"]),
        ("rt1", "P1", "rt1", [f"{rt}/ckpt_{rs}.pt"], [f"train_rt1_{tag}_s{seed}"]),
        ("executor_raw", "P1", "executor", [f"{ex}/ckpt_{es}.pt"], [f"train_executor_{tag}_s{seed}"]),
    ]
    po = f"{res}/planner_only_s{seed}"
    jobs.append(dict(name=f"eval_{tag}_planner_only_s{seed}", resource="cpu", deps=[f"train_planner_full_{tag}_s{seed}"],
                     done=exists(f"{po}/planner_only.json"),
                     cmd=py("calvin", "-m", "hvla.eval.calvin_planner_only", "--planner", f"{pl}/ckpt_last.pt", "--out", po)))
    for model, proto, agent, cks, deps in evals:
        out = f"{res}/{proto}_{model}_s{seed}" + ("" if n_chains == 1000 else f"_n{n_chains}")
        cmd = calvin_eval_cmd("--protocol", proto, "--agent", agent, "--executor", cks[0], "--out", out,
                              "--train-split", sp, "--num-chains", str(n_chains), "--nw", "4" if COLAB else "2", "--k", "4")
        if agent == "hierarchical":
            cmd += ["--planner", cks[1]]
        jobs.append(dict(name=f"eval_{tag}_{proto}_{model}_s{seed}", resource="cpu", deps=deps,
                         heartbeat=[f"{out}/chains.w*of4.jsonl"], stall_min=30,
                         done=eval_complete(out, n_chains), cmd=cmd))
    return jobs


def rlbench_main(seed=0, steps=20000):
    """RLBench PerAct-18 main comparison (D10 stage 1c): hierarchical (planner + sub-goal executor) vs the flat baseline
    (the same executor network given the task's variation description). Both executors get the SAME budget
    (the trainer default, 20k steps x 32 ~ 15 epochs of 42.6k transitions; no separate PI decision on the RLBench
    budget exists, flagged in Entry 31). Planner: 3 epochs, as on CALVIN.
    Evaluation jobs are added after the RLBench evaluation harness has passed its smoke test."""
    store_local = os.path.join(paths.RLBENCH_STORE, "train", ".complete")
    store_drive = os.path.join(paths.DATA, "rlbench", "store", "train", ".complete")
    src_local, dst_drive = os.path.join(paths.RLBENCH_STORE, "train"), os.path.join(paths.DATA, "rlbench", "store")
    r = "runs/rlbench"
    ex, fl, pl = f"{r}/executor_s{seed}", f"{r}/flat_s{seed}", f"{r}/planner_s{seed}"
    jobs = [
        # memmap store (built locally; a copy on Drive restores it in later sessions)
        dict(name="build_rlbench_store_train", resource="prep", deps=["prep_rlbench_train"],
             done=(lambda: os.path.exists(store_drive)) if COLAB else (lambda: os.path.exists(store_local)),
             cmd=(["bash", "-c", f"python3 -m hvla.data.rlbench_dataset train && mkdir -p {dst_drive} && "
                                 f"rsync -a --exclude .complete {src_local} {dst_drive}/ && cp {store_local} {store_drive}"]
                  if COLAB else py("train", "-m", "hvla.data.rlbench_dataset", "train"))),
        dict(name="stage_rlbench_store_train", resource="gpu", session_local=True, deps=["build_rlbench_store_train"],
             done=lambda: os.path.exists(store_local),
             cmd=(["bash", "-c", f"mkdir -p {paths.RLBENCH_STORE} && rsync -a {os.path.dirname(store_drive)} {paths.RLBENCH_STORE}/"]
                  if COLAB else ["cmd", "/c", "echo store is local"])),
        dict(name=f"rlbench_planner_data", resource="gpu", deps=["stage_rlbench_store_train"],
             done=exists(os.path.join(paths.RLBENCH_PLANNER, "rlbench_validation_vis.npz")),
             cmd=py("train", "-m", "hvla.rlbench.planner_data", "--split", "train")),
        dict(name=f"train_rlbench_executor_s{seed}", resource="gpu", deps=["stage_rlbench_store_train"],
             done=exists(f"{ex}/ckpt_{steps}.pt"),
             cmd=py("train", "-m", "hvla.train.train_rlbench_executor", "--text-mode", "subgoal", "--seed", str(seed),
                    "--steps", str(steps), "--workers", "3", "--shift-pad", "0", "--coll-label", "kf",   # recipe r1
                    "--out", ex)),
        dict(name=f"train_rlbench_flat_s{seed}", resource="gpu", deps=["stage_rlbench_store_train"],
             done=exists(f"{fl}/ckpt_{steps}.pt"),
             cmd=py("train", "-m", "hvla.train.train_rlbench_executor", "--text-mode", "instruction", "--seed", str(seed),
                    "--steps", str(steps), "--workers", "3", "--shift-pad", "0", "--coll-label", "kf",   # recipe r1
                    "--out", fl)),
        dict(name=f"train_rlbench_planner_s{seed}", resource="gpu", deps=["rlbench_planner_data"],
             done=exists(f"{pl}/ckpt_last.pt"),
             cmd=py("train", "-m", "hvla.train.train_planner", "--split", "rlbench", "--planner-dir", paths.RLBENCH_PLANNER,
                    "--seed", str(seed), "--out", pl)),
    ]
    # closed-loop evaluation on the 18 x 25 PerAct test episodes (harness validated on Colab, Entry 31). Colab only:
    # the laptop cannot run it within its memory budget next to training.
    def complete(out):
        # protocol 2 = harness with PerAct's renderer and without the extra init_episode (Entry 42); v1 summaries
        # (set aside in results/rlbench/_set_aside_2026-09-26_protocol_v1) never count as done
        def f():
            p = os.path.join(ROOT, out, "summary.json")
            if not os.path.exists(p):
                return False
            s = json.load(open(p))
            return bool(s.get("complete")) and s.get("protocol") == 2
        return f
    res = "results/rlbench"
    for name, agent, deps, extra in (
            ("flat", "flat", [f"train_rlbench_flat_s{seed}"], ["--executor", f"{fl}/ckpt_{steps}.pt"]),
            ("hierarchical", "hierarchical", [f"train_rlbench_executor_s{seed}", f"train_rlbench_planner_s{seed}"],
             ["--executor", f"{ex}/ckpt_{steps}.pt", "--planner", f"{pl}/ckpt_last.pt"])):
        out = f"{res}/{name}_s{seed}"
        if COLAB:
            # "prep" slot (idle once data prep is done), so RLBench evals run next to the CALVIN evals on the
            # otherwise idle cores instead of queueing behind them (Entry 38); 4 CoppeliaSim workers
            jobs.append(dict(name=f"eval_rlbench_{name}_s{seed}", resource="prep", deps=deps, done=complete(out),
                             cmd=["bash", f"{REPO}/colab/rlbench_eval.sh", "--agent", agent, *extra, "--out", out, "--nw", "4"]))
    # recipe r2 (Entry 42): the r1 trainer lacked the CALVIN recipe's DrQ random-shift augmentation (now label-
    # consistent) and took the ignore-collisions label at the keyframe instead of PerAct's keyframe-1. Same network,
    # same budget (20k x 32), same planner; only these two fixes. r1 results are kept for the record.
    ex2, fl2 = f"{r}/executor_r2_s{seed}", f"{r}/flat_r2_s{seed}"
    coll_local = os.path.join(paths.RLBENCH_STORE, "train", "coll_kfm1.npy")
    jobs += [
        dict(name="rlbench_coll_labels", resource="gpu", session_local=True, deps=["stage_rlbench_store_train"],
             done=lambda: os.path.exists(coll_local),
             cmd=(["bash", f"{REPO}/colab/env.sh", "rlbench", "-m", "hvla.rlbench.coll_labels"] if COLAB
                  else py("rlbench", "-m", "hvla.rlbench.coll_labels"))),
        dict(name=f"train_rlbench_executor_r2_s{seed}", resource="gpu", deps=["stage_rlbench_store_train", "rlbench_coll_labels"],
             done=exists(f"{ex2}/ckpt_{steps}.pt"),
             cmd=py("train", "-m", "hvla.train.train_rlbench_executor", "--text-mode", "subgoal", "--seed", str(seed),
                    "--steps", str(steps), "--workers", "3", "--shift-pad", "6", "--coll-label", "kfm1", "--depth-ref", "pixel", "--out", ex2)),
        dict(name=f"train_rlbench_flat_r2_s{seed}", resource="gpu", deps=["stage_rlbench_store_train", "rlbench_coll_labels"],
             done=exists(f"{fl2}/ckpt_{steps}.pt"),
             cmd=py("train", "-m", "hvla.train.train_rlbench_executor", "--text-mode", "instruction", "--seed", str(seed),
                    "--steps", str(steps), "--workers", "3", "--shift-pad", "6", "--coll-label", "kfm1", "--depth-ref", "pixel", "--out", fl2)),
    ]
    # recipe r3 (Entry 42) = r2 + depth-offset reference at the patch centre (the r2 diagnostics traced half of the
    # >30 cm errors to the continuous-pixel reference); chosen vs r2 on held-out VALIDATION frames only
    ex3, fl3 = f"{r}/executor_r3_s{seed}", f"{r}/flat_r3_s{seed}"
    for nm, mode, out_dir in (("executor", "subgoal", ex3), ("flat", "instruction", fl3)):
        jobs.append(dict(name=f"train_rlbench_{nm}_r3_s{seed}", resource="gpu", deps=["stage_rlbench_store_train", "rlbench_coll_labels"],
                         done=exists(f"{out_dir}/ckpt_{steps}.pt"),
                         cmd=py("train", "-m", "hvla.train.train_rlbench_executor", "--text-mode", mode, "--seed", str(seed),
                                "--steps", str(steps), "--workers", "3", "--shift-pad", "6", "--coll-label", "kfm1",
                                "--depth-ref", "patch_center", "--out", out_dir)))
    # recipe r4 (Entry 43) = r3 + world-XYZ input from the front depth camera, rotation/gripper conditioned on the chosen
    # patch, workspace-bounded decoding. Same budget in steps (20k); the batch uses the idle VRAM only if the throughput
    # pilot shows the same wall-clock time (R4_BATCH). Chosen vs r3 on held-out VALIDATION frames (Entry 43 rule).
    R4_BATCH = "32"
    ex4, fl4 = f"{r}/executor_r4_s{seed}", f"{r}/flat_r4_s{seed}"
    for nm, mode, out_dir in (("executor", "subgoal", ex4), ("flat", "instruction", fl4)):
        jobs.append(dict(name=f"train_rlbench_{nm}_r4_s{seed}", resource="gpu", deps=["stage_rlbench_store_train", "rlbench_coll_labels"],
                         done=exists(f"{out_dir}/ckpt_{steps}.pt"),
                         cmd=py("train", "-m", "hvla.train.train_rlbench_executor", "--text-mode", mode, "--seed", str(seed),
                                "--steps", str(steps), "--batch", R4_BATCH, "--workers", "4", "--shift-pad", "6",
                                "--coll-label", "kfm1", "--depth-ref", "patch_center", "--r4", "--out", out_dir)))
    if COLAB:
        for name, agent, deps, extra in (
                ("flat_r4", "flat", [f"train_rlbench_flat_r4_s{seed}"], ["--executor", f"{fl4}/ckpt_{steps}.pt"]),
                ("hierarchical_r4", "hierarchical", [f"train_rlbench_executor_r4_s{seed}", f"train_rlbench_planner_s{seed}"],
                 ["--executor", f"{ex4}/ckpt_{steps}.pt", "--planner", f"{pl}/ckpt_last.pt"])):
            out = f"{res}/{name}_s{seed}"
            jobs.append(dict(name=f"eval_rlbench_{name}_s{seed}", resource="prep", deps=deps, done=complete(out),
                             cmd=["bash", f"{REPO}/colab/rlbench_eval.sh", "--agent", agent, *extra, "--out", out, "--nw", "4"]))
    if COLAB:
        for name, agent, deps, extra in (
                ("flat_r3", "flat", [f"train_rlbench_flat_r3_s{seed}"], ["--executor", f"{fl3}/ckpt_{steps}.pt"]),
                ("hierarchical_r3", "hierarchical", [f"train_rlbench_executor_r3_s{seed}", f"train_rlbench_planner_s{seed}"],
                 ["--executor", f"{ex3}/ckpt_{steps}.pt", "--planner", f"{pl}/ckpt_last.pt"])):
            out = f"{res}/{name}_s{seed}"
            jobs.append(dict(name=f"eval_rlbench_{name}_s{seed}", resource="prep", deps=deps, done=complete(out),
                             cmd=["bash", f"{REPO}/colab/rlbench_eval.sh", "--agent", agent, *extra, "--out", out, "--nw", "4"]))
    if COLAB:
        for name, agent, deps, extra in (
                ("flat_r2", "flat", [f"train_rlbench_flat_r2_s{seed}"], ["--executor", f"{fl2}/ckpt_{steps}.pt"]),
                ("hierarchical_r2", "hierarchical", [f"train_rlbench_executor_r2_s{seed}", f"train_rlbench_planner_s{seed}"],
                 ["--executor", f"{ex2}/ckpt_{steps}.pt", "--planner", f"{pl}/ckpt_last.pt"])):
            out = f"{res}/{name}_s{seed}"
            jobs.append(dict(name=f"eval_rlbench_{name}_s{seed}", resource="prep", deps=deps, done=complete(out),
                             cmd=["bash", f"{REPO}/colab/rlbench_eval.sh", "--agent", agent, *extra, "--out", out, "--nw", "4"]))
    if COLAB:
        # harness check (not a method): replay of the test demos' own keyframes = the ceiling this harness allows
        out = f"{res}/expert_replay"
        jobs.append(dict(name="eval_rlbench_expert_replay", resource="prep", deps=["prep_rlbench_test"], done=complete(out),
                         cmd=["bash", f"{REPO}/colab/rlbench_eval.sh", "--agent", "expert", "--out", out, "--nw", "4"]))
    return jobs


def alfred_main(seed=0, steps=40000):
    """ALFRED main comparison (D10 stage 1d): hierarchical (planner + sub-goal executor) vs the flat baseline (the same
    executor network given the language instruction), in BOTH D19 language settings, reported separately:
    'g' = goal only (task_desc), 's' = goal + step-by-step high_descs. One executor (PDDL sub-goal input) is shared by
    both settings; planner and flat are trained per setting. D20: executor and flat 40k x 64 each; planner 3 epochs
    (T5 caps raised for ALFRED: target 160 tokens, source 192 (g) / 448 (s); docs/ALFRED_REVIEW.md). Frames
    re-rendered with the official replay (A6) straight into Drive. The training store is rebuilt on the local SSD in
    each session that still trains on it; only its stats.json is kept on Drive (the eval's sub-goal timeout).
    Colab only (THOR 2.1.0 players on Xvfb :99)."""
    if not COLAB:
        return []
    r, res = "runs/alfred", "results/alfred"
    ex = f"{r}/executor_s{seed}"
    fl = {lang: f"{r}/flat_{lang}_s{seed}" for lang in ("g", "s")}
    pl = {lang: f"{r}/planner_{lang}_s{seed}" for lang in ("g", "s")}
    store = os.path.join(paths.FAST, "data", "alfred", "store", "train")
    stats_drive = os.path.join(paths.DATA, "alfred", "store", "train")
    planner_dir = os.path.join(paths.DATA, "alfred", "planner")
    pdata = {lang: os.path.join(planner_dir, f"alfred_{lang}_validation_vis.npz") for lang in ("g", "s")}
    consumers = [f"{ex}/ckpt_{steps}.pt"] + [f"{fl[l]}/ckpt_{steps}.pt" for l in ("g", "s")] + list(pdata.values())
    src_len = {"g": "192", "s": "448"}
    jobs = [
        dict(name="render_alfred_train", resource="prep", deps=["download_alfred_json"],
             done=exists(os.path.join(paths.ALFRED_RENDERS, "train.complete")),
             heartbeat=[os.path.join(paths.ALFRED_RENDERS, "train", "*.npz")], stall_min=15,
             cmd=["bash", f"{REPO}/colab/alfred_render.sh", "train", "3"]),
        dict(name="build_alfred_store_train", resource="prep", session_local=True, deps=["render_alfred_train"],
             done=lambda: os.path.exists(os.path.join(store, ".complete")) or all(exists(c)() for c in consumers),
             cmd=["bash", "-c", f"python3 -m hvla.alfred.store train && mkdir -p '{stats_drive}' && "
                                f"cp {store}/stats.json '{stats_drive}/'"]),
        dict(name=f"train_alfred_executor_s{seed}", resource="gpu", deps=["build_alfred_store_train"],
             done=exists(consumers[0]),
             cmd=py("train", "-m", "hvla.train.train_alfred_executor", "--text-mode", "subgoal", "--seed", str(seed),
                    "--steps", str(steps), "--workers", "4", "--shift-pad", "15", "--out", ex)),
    ]
    for lang, mode in (("g", "goal"), ("s", "goal_steps")):
        jobs += [
            dict(name=f"alfred_planner_data_{lang}", resource="gpu", deps=["build_alfred_store_train"],
                 done=exists(pdata[lang]), cmd=py("train", "-m", "hvla.alfred.planner_data", "--lang", lang)),
            dict(name=f"train_alfred_flat_{lang}_s{seed}", resource="gpu", deps=["build_alfred_store_train"],
                 done=exists(f"{fl[lang]}/ckpt_{steps}.pt"),
                 cmd=py("train", "-m", "hvla.train.train_alfred_executor", "--text-mode", mode, "--seed", str(seed),
                        "--steps", str(steps), "--workers", "4", "--shift-pad", "15", "--out", fl[lang])),
            dict(name=f"train_alfred_planner_{lang}_s{seed}", resource="gpu", deps=[f"alfred_planner_data_{lang}"],
                 done=exists(f"{pl[lang]}/ckpt_last.pt"),
                 cmd=py("train", "-m", "hvla.train.train_planner", "--split", f"alfred_{lang}", "--planner-dir", planner_dir,
                        "--max-src-len", src_len[lang], "--max-tgt-len", "160", "--seed", str(seed), "--out", pl[lang])),
        ]

    def complete(out):
        def f():
            p = os.path.join(ROOT, out, "summary.json")
            return os.path.exists(p) and bool(json.load(open(p)).get("complete"))
        return f
    for lang in ("g", "s"):
        for split in ("valid_seen", "valid_unseen"):
            for name, deps, extra in (
                    ("hierarchical", [f"train_alfred_executor_s{seed}", f"train_alfred_planner_{lang}_s{seed}"],
                     ["--executor", f"{ex}/ckpt_{steps}.pt", "--planner", f"{pl[lang]}/ckpt_last.pt"]),
                    ("flat", [f"train_alfred_flat_{lang}_s{seed}"], ["--executor", f"{fl[lang]}/ckpt_{steps}.pt"])):
                out = f"{res}/{split}/{name}_{lang}_s{seed}"
                jobs.append(dict(name=f"eval_alfred_{split}_{name}_{lang}_s{seed}", resource="gpu", deps=deps,
                                 done=complete(out),
                                 cmd=["bash", f"{REPO}/colab/alfred_eval.sh", "--split", split, "--agent", name,
                                      "--lang", lang, *extra, "--out", out, "--nw", "4"]))
    return jobs


def rlbench_r4_seed(seed, steps=20000):
    """Stage 2: Additional random seeds (1 and 2) for RLBench PerAct-18 recipe r4."""
    r, res = "runs/rlbench", "results/rlbench"
    pl = f"{r}/planner_s{seed}"
    ex4, fl4 = f"{r}/executor_r4_s{seed}", f"{r}/flat_r4_s{seed}"
    jobs = [
        dict(name=f"train_rlbench_planner_s{seed}", resource="gpu", deps=["rlbench_planner_data"],
             done=exists(f"{pl}/ckpt_last.pt"),
             cmd=py("train", "-m", "hvla.train.train_planner", "--split", "rlbench", "--planner-dir", paths.RLBENCH_PLANNER,
                    "--seed", str(seed), "--out", pl)),
        dict(name=f"train_rlbench_executor_r4_s{seed}", resource="gpu", deps=["stage_rlbench_store_train", "rlbench_coll_labels"],
             done=exists(f"{ex4}/ckpt_{steps}.pt"),
             cmd=py("train", "-m", "hvla.train.train_rlbench_executor", "--text-mode", "subgoal", "--seed", str(seed),
                    "--steps", str(steps), "--batch", "32", "--workers", "4", "--shift-pad", "6",
                    "--coll-label", "kfm1", "--depth-ref", "patch_center", "--r4", "--out", ex4)),
        dict(name=f"train_rlbench_flat_r4_s{seed}", resource="gpu", deps=["stage_rlbench_store_train", "rlbench_coll_labels"],
             done=exists(f"{fl4}/ckpt_{steps}.pt"),
             cmd=py("train", "-m", "hvla.train.train_rlbench_executor", "--text-mode", "instruction", "--seed", str(seed),
                    "--steps", str(steps), "--batch", "32", "--workers", "4", "--shift-pad", "6",
                    "--coll-label", "kfm1", "--depth-ref", "patch_center", "--r4", "--out", fl4)),
    ]
    def complete(out):
        def f():
            p = os.path.join(ROOT, out, "summary.json")
            return os.path.exists(p) and bool(json.load(open(p)).get("complete"))
        return f
    if COLAB:
        for name, agent, deps, extra in (
                ("flat_r4", "flat", [f"train_rlbench_flat_r4_s{seed}"], ["--executor", f"{fl4}/ckpt_{steps}.pt"]),
                ("hierarchical_r4", "hierarchical", [f"train_rlbench_executor_r4_s{seed}", f"train_rlbench_planner_s{seed}"],
                 ["--executor", f"{ex4}/ckpt_{steps}.pt", "--planner", f"{pl}/ckpt_last.pt"])):
            out = f"{res}/{name}_s{seed}"
            res_slot = "gpu" if (seed == 2 and agent == "hierarchical") else "cpu"
            jobs.append(dict(name=f"eval_rlbench_{name}_s{seed}", resource=res_slot, deps=deps, done=complete(out),
                             cmd=["bash", f"{REPO}/colab/rlbench_eval.sh", "--agent", agent, *extra, "--out", out, "--nw", "4"]))
    return jobs


def calvin_stage2_ablations(tag="D", seed=0):
    """Stage 2: Mechanistic component and termination-gate ablations on CALVIN task_D_D."""
    r, res = "runs/calvin", f"results/calvin/{tag}"
    ex = f"{r}/executor_{tag}_s{seed}"
    pl = f"{r}/planner_full_{tag}_s{seed}"
    jobs = []
    # 1. Planner component training ablations (-vision, -memory, -plan_tokens)
    for abl_flag, abl_name in (
            ("--no-vision", "planner_no_vision"),
            ("--no-memory", "planner_no_memory"),
            ("--no-plan-tokens", "planner_no_plan_tokens")):
        out_dir = f"{r}/{abl_name}_{tag}_s{seed}"
        jobs.append(dict(
            name=f"train_calvin_{abl_name}_{tag}_s{seed}", resource="gpu",
            deps=[f"stage_calvin_{tag}"], done=exists(f"{out_dir}/ckpt_last.pt"),
            cmd=py("train", "-m", "hvla.train.train_planner", "--split", f"task_{tag}_{tag}",
                   "--seed", str(seed), abl_flag, "--out", out_dir)))

    def complete(out):
        def f():
            p = os.path.join(ROOT, out, "summary.json")
            return os.path.exists(p) and bool(json.load(open(p)).get("complete"))
        return f

    if COLAB:
        # 2. Closed-loop 200-chain evaluations of component ablations
        jobs.append(dict(
            name=f"eval_{tag}_P2_hierarchical_no_memory_s{seed}", resource="cpu",
            deps=[f"train_executor_{tag}_s{seed}", f"train_planner_full_{tag}_s{seed}"],
            done=complete(f"{res}/P2_hierarchical_no_memory_s{seed}"),
            cmd=["bash", f"{REPO}/colab/calvin_vec_eval.sh", "--protocol", "P2", "--agent", "hierarchical",
                 "--executor", f"{ex}/ckpt_{40000 if tag=='D' else 60000}.pt",
                 "--planner", f"{pl}/ckpt_last.pt", "--no-memory",
                 "--train-split", f"task_{tag}_{tag}", "--num-chains", "200",
                 "--out", f"{res}/P2_hierarchical_no_memory_s{seed}", "--nw", "2"]))

        jobs.append(dict(
            name=f"eval_{tag}_P2_hierarchical_no_vision_s{seed}", resource="cpu",
            deps=[f"train_executor_{tag}_s{seed}", f"train_calvin_planner_no_vision_{tag}_s{seed}"],
            done=complete(f"{res}/P2_hierarchical_no_vision_s{seed}"),
            cmd=["bash", f"{REPO}/colab/calvin_vec_eval.sh", "--protocol", "P2", "--agent", "hierarchical",
                 "--executor", f"{ex}/ckpt_{40000 if tag=='D' else 60000}.pt",
                 "--planner", f"{r}/planner_no_vision_{tag}_s{seed}/ckpt_last.pt",
                 "--train-split", f"task_{tag}_{tag}", "--num-chains", "200",
                 "--out", f"{res}/P2_hierarchical_no_vision_s{seed}", "--nw", "2"]))

        jobs.append(dict(
            name=f"eval_{tag}_P2_hierarchical_no_plan_tokens_s{seed}", resource="cpu",
            deps=[f"train_executor_{tag}_s{seed}", f"train_calvin_planner_no_plan_tokens_{tag}_s{seed}"],
            done=complete(f"{res}/P2_hierarchical_no_plan_tokens_s{seed}"),
            cmd=["bash", f"{REPO}/colab/calvin_vec_eval.sh", "--protocol", "P2", "--agent", "hierarchical",
                 "--executor", f"{ex}/ckpt_{40000 if tag=='D' else 60000}.pt",
                 "--planner", f"{r}/planner_no_plan_tokens_{tag}_s{seed}/ckpt_last.pt",
                 "--train-split", f"task_{tag}_{tag}", "--num-chains", "200",
                 "--out", f"{res}/P2_hierarchical_no_plan_tokens_s{seed}", "--nw", "2"]))

        # 3. Calibrated-done termination gate evaluation (done_threshold 0.85, done_patience 5, min_steps 25)
        for proto, n_ch in (("P1", "1000"), ("P2", "1000")):
            out = f"{res}/{proto}_hierarchical_calibrated_done_s{seed}"
            jobs.append(dict(
                name=f"eval_{tag}_{proto}_hierarchical_calibrated_done_s{seed}", resource="cpu",
                deps=[f"train_executor_{tag}_s{seed}", f"train_planner_full_{tag}_s{seed}"],
                done=complete(out),
                cmd=["bash", f"{REPO}/colab/calvin_vec_eval.sh", "--protocol", proto, "--agent", "hierarchical",
                     "--executor", f"{ex}/ckpt_{40000 if tag=='D' else 60000}.pt",
                     "--planner", f"{pl}/ckpt_last.pt",
                     "--done-threshold", "0.85", "--done-patience", "5", "--min-steps", "25",
                     "--train-split", f"task_{tag}_{tag}", "--num-chains", n_ch,
                     "--out", out, "--nw", "2"]))
    return jobs


HEARTBEAT_FILES = {
    "train_": ["metrics.jsonl", "train.log", "ckpt_last.pt", "resume.pt"],
    "eval_": ["chains*.jsonl", "episodes*.jsonl", "worker*.log", "summary.json", "planner_only*"],
}


def add_heartbeats(jobs, stall_min=30):
    """Stall watchdog config (Entry 38): every train_/eval_ job whose command has --out <dir> gets heartbeat globs in
    that dir; if none of them changes for stall_min minutes, the orchestrator kills and retries the job."""
    for j in jobs:
        cmd = j["cmd"]
        if "--out" not in cmd:
            continue
        out = cmd[cmd.index("--out") + 1]
        out = out if os.path.isabs(out) else os.path.join(ROOT, out)
        for prefix, files in HEARTBEAT_FILES.items():
            if j["name"].startswith(prefix):
                j.setdefault("heartbeat", [os.path.join(out, f) for f in files])
                # RLBench/ALFRED evals first unpack/stage data (~10-20 min) before their first episode
                j.setdefault("stall_min", 45 if ("rlbench" in j["name"] or "alfred" in j["name"]) else stall_min)
    return jobs


def build_jobs():
    """Breadth-first order (D10): data, then the main comparison on every benchmark, then seeds/ablations/baselines.
    Stages for RLBench and ALFRED training/evaluation are appended here as their pipelines are completed."""
    jobs = data_jobs() + rlbench_prep()
    jobs += calvin_main("D")      # stage 1a: CALVIN D->D, main comparison, seed 0, 1000 chains
    jobs += calvin_main("ABC")    # stage 1b: CALVIN ABC->D, main comparison, seed 0, 1000 chains
    jobs += rlbench_main()        # stage 1c: RLBench PerAct-18 main comparison, seed 0 (training; evals after smoke test)
    jobs += alfred_main()         # stage 1d: ALFRED main comparison, seed 0 (D19 g and s)
    jobs += calvin_stage2_ablations("D")  # stage 2: CALVIN ablations & calibrated done gate
    jobs += rlbench_r4_seed(1)    # stage 2: RLBench PerAct-18 r4 seed 1
    jobs += rlbench_r4_seed(2)    # stage 2: RLBench PerAct-18 r4 seed 2
    jobs += calvin_full_downloads()   # D15 archive (large, low priority)
    return add_heartbeats(jobs)
