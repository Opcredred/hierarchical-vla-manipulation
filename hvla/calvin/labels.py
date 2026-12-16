"""Per-window labels for CALVIN language-annotated windows, computed with the official oracle.

For every annotated window (start s, end e, task T) of a split/part:
  * completion frame c: the first frame f in (s, e] at which the CURRENT official task oracle
    (calvin_env/conf/tasks/new_playtable_tasks.yaml, the one used at evaluation) reports T solved
    relative to the window's start state: oracle.get_task_info_for_set(info(s), info(f), {T}).
    Not found -> c = -1, and the executor's `done` loss is masked for that window.
    Why not always "window end": the annotations were produced with an older oracle. CALVIN
    changed rotation (2022-01-10, "rotation task requires surfaces at the end") and push/lift
    (2022-02-17) definitions, so many rotate/push windows end before the current oracle
    counts the task as done (RESEARCH_LOG Entry 14).
  * symbolic state (hvla.calvin.symbolic, validated 1000/1000 on official states) at s and at c.
    Used to compose feasible planner-training chains (decision A3) and for plan metrics.

States are restored exactly like env.reset(robot_obs, scene_obs), i.e. scene.reset + robot.reset +
one stepSimulation, minus the camera render (labels need no images). ABC→D training frames are
labelled in their own scene (A/B/C per `scene_info.npy`), validation frames in scene D.

Output: <out>/<split>_<part>_labels.npz. Run (WSL env 'calvin'):
  bash scripts/wsl_calvin_env.sh -m hvla.calvin.labels --split task_D_D --part training
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from hvla import paths
from hvla.calvin import sim, symbolic
from hvla.data.calvin_shards import CalvinShardIndex



def restore(env, robot_obs, scene_obs):
    env.scene.reset(scene_obs)
    env.robot.reset(robot_obs)
    env.p.stepSimulation(physicsClientId=env.cid)
    return env.get_info()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--part", required=True, choices=["training", "validation"])
    ap.add_argument("--shards", default=paths.CALVIN_SHARDS)
    ap.add_argument("--meta", default=paths.CALVIN_META)
    ap.add_argument("--out", default=paths.CALVIN_LABELS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--wid", type=int, default=0, help="worker id (process windows w with w %% nw == wid)")
    ap.add_argument("--nw", type=int, default=1, help="number of parallel workers")
    ap.add_argument("--merge", action="store_true", help="merge the per-worker part files and exit")
    a = ap.parse_args()
    if a.merge:
        return merge(a)
    os.makedirs(a.out, exist_ok=True)
    meta = Path(a.meta) / a.split / a.part
    ann = np.load(meta / "lang_annotations" / "auto_lang_ann.npy", allow_pickle=True).item()
    idx = [(int(s), int(e)) for s, e in ann["info"]["indx"]]
    tasks, texts = ann["language"]["task"], ann["language"]["ann"]
    n = len(idx) if not a.limit else min(a.limit, len(idx))
    mine = [w for w in range(n) if w % a.nw == a.wid]

    # which scene each training frame belongs to (ABC→D has A/B/C; D→D only D)
    scene_info = np.load(Path(a.meta) / a.split / "training" / "scene_info.npy", allow_pickle=True).item()

    def scene_of(fid):
        if a.part == "validation":
            return None  # validation config = scene D
        for sc, (lo, hi) in scene_info.items():
            if lo <= fid <= hi:
                return sc
        raise ValueError(f"frame {fid} not in any scene interval {scene_info}")

    from calvin_agent.evaluation.multistep_sequences import tasks as _  # noqa: F401  (ensures official model importable)
    from omegaconf import OmegaConf
    import hydra
    oracle = hydra.utils.instantiate(OmegaConf.load(sim.CALVIN_ROOT / "calvin_env/conf/tasks/new_playtable_tasks.yaml"))

    envs = {}

    def get_env(sc):
        if sc not in envs:
            # labels need no rendering -> no EGL context per scene
            envs[sc] = sim.make_env(meta if sc is None else Path(a.meta) / a.split / "training", scene=sc, use_egl=False)
        return envs[sc]

    shards = CalvinShardIndex(os.path.join(a.shards, a.split, a.part), cache_shards=4)
    rec = {k: [] for k in ("start", "end", "completion", "task", "ann", "scene", "sym_start", "sym_end", "prov_start")}
    t0, n_found = time.time(), 0
    rec["window"] = []
    for j, w in enumerate(mine):
        s, e = idx[w]
        task = tasks[w]
        win = shards.get_window(s, e, keys=["robot_obs", "scene_obs"])
        sc = scene_of(s)
        env = get_env(sc)
        surfaces = sim.scene_surfaces(env)
        start_info = restore(env, win["robot_obs"][0], win["scene_obs"][0])
        sym_s, prov_s = symbolic.symbolic_state(start_info, surfaces)
        c, sym_e = -1, None
        for f in range(s + 1, e + 1):
            info = restore(env, win["robot_obs"][f - s], win["scene_obs"][f - s])
            if oracle.get_task_info_for_set(start_info, info, {task}):
                c = f
                sym_e, _ = symbolic.symbolic_state(info, surfaces)
                break
        if c < 0:
            info = restore(env, win["robot_obs"][-1], win["scene_obs"][-1])
            sym_e, _ = symbolic.symbolic_state(info, surfaces)
        n_found += int(c >= 0)
        rec["window"].append(w)
        for k, v in (("start", s), ("end", e), ("completion", c), ("task", task), ("ann", texts[w]),
                     ("scene", sc or "calvin_scene_D"), ("sym_start", json.dumps(sym_s)),
                     ("sym_end", json.dumps(sym_e)), ("prov_start", json.dumps(prov_s))):
            rec[k].append(v)
        k = j + 1
        if k % 250 == 0 or k == len(mine):
            dt = time.time() - t0
            print(f"[{a.split}/{a.part} w{a.wid}/{a.nw}] {k}/{len(mine)} windows, completion found {n_found}/{k} "
                  f"({100 * n_found / k:.1f}%), {k / dt:.1f} win/s, ETA {(len(mine) - k) / (k / dt) / 60:.1f} min",
                  flush=True)
    suffix = "" if a.nw == 1 else f".part{a.wid}of{a.nw}"
    out = Path(a.out) / f"{a.split}_{a.part}_labels{suffix}.npz"
    np.savez(out, **{k: np.array(v) for k, v in rec.items()})
    comp = np.array(rec["completion"]); end = np.array(rec["end"])
    ok = comp >= 0
    print(f"saved {out}: {len(mine)} windows; completion found {ok.sum()} ({100 * ok.mean():.2f}%); "
          f"frames before window end: median {np.median(end[ok] - comp[ok]):.0f}, max {(end[ok] - comp[ok]).max()}",
          flush=True)
    os._exit(0)


def merge(a):
    """Concatenate <split>_<part>_labels.partKofN.npz files (ordered by window index)."""
    parts = sorted(Path(a.out).glob(f"{a.split}_{a.part}_labels.part*of{a.nw}.npz"))
    assert len(parts) == a.nw, f"expected {a.nw} part files, found {len(parts)}"
    data = [dict(np.load(p)) for p in parts]
    keys = data[0].keys()
    cat = {k: np.concatenate([d[k] for d in data]) for k in keys}
    order = np.argsort(cat["window"])
    cat = {k: v[order] for k, v in cat.items()}
    assert np.array_equal(cat["window"], np.arange(len(order))), "missing or duplicate windows"
    out = Path(a.out) / f"{a.split}_{a.part}_labels.npz"
    np.savez(out, **cat)
    ok = cat["completion"] >= 0
    print(f"merged {len(parts)} parts -> {out}: {len(order)} windows, completion found {ok.sum()} ({100 * ok.mean():.2f}%)")
    for p in parts:
        p.unlink()


if __name__ == "__main__":
    import sys
    import traceback
    try:
        main()
    except Exception:  # noqa: BLE001 - a crashed simulator process can hang on exit instead of terminating
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
