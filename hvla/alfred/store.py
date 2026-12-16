"""ALFRED training data: memory-mapped store built from the re-rendered trajectories + torch-style dataset.

`build_store(split)` reads <ALFRED_RENDERS>/<split>/*.npz (hvla/alfred/render.py) and writes
<ALFRED_STORE>/<split>/ (Colab: local SSD; the orchestrator keeps a Drive copy, as for RLBench):
  frames.bin + frames_off.npy   concatenated JPEG bytes (300x300) and offsets; per trajectory T+1 frames
                                (frame t is observed before low action t; frame T after the last action)
  arrays.npz                    per frame: traj, t, action (ACTION_ID, -1 on the final frame), high_idx (-1 on the
                                final frame), mask_row (row in masks, -1 if the action has no mask)
  masks.npy                     [M,16,16] float16 interaction masks (ALFRED's own masks, area-pooled to the grid)
  trajs.json                    per trajectory: name, task_type, scene, goals (task_desc of every annotation),
                                steps (the high_descs of every annotation, aligned with goals; D19 setting 's'),
                                subgoals (expert PDDL phrases, hvla.alfred.common.expert_plan), frame0, n_actions
  stats.json                    counts, exclusions, expert segment-length statistics
Trajectories whose replay did not reach the goal or had failed actions are excluded (counted in stats.json).

Samples (ALFREDDataset):
  text_mode 'subgoal' (executor of the hierarchical system): for every low action t of segment j: (frame t,
      sub-goal j, previous action, action t, done=0); per segment one extra `done` sample: (the frame after the
      segment's last action, sub-goal j, previous action, no action target, done=1).
  text_mode 'goal' (flat baseline, D19 setting 'g'): (frame t, a random annotation's task_desc, previous
      action, action t, done=0), plus (final frame, goal, previous action, no action target, done=1) = STOP.
  text_mode 'goal_steps' (flat baseline, D19 setting 's'): the same samples; text = a random annotation's
      task_desc + its high_descs (hvla.alfred.common.lang_text).
Validation: 5% of trajectories held out (fixed seed 1234, as for RLBench), shared by the executor, flat and planner.
"""
import io
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import numpy as np

from hvla import paths
from hvla.alfred.common import ACTION_ID, INTERACT, NO_ACTION, decompress_mask, expert_plan, lang_text, mask_to_grid

STORE = os.environ.get("HVLA_ALFRED_STORE", os.path.join(paths.FAST, "data", "alfred", "store"))


def val_names(names: List[str]) -> set:
    names = sorted(names)
    return set(random.Random(1234).sample(names, max(1, len(names) // 20)))


def _load(path):
    z = np.load(path, allow_pickle=True)
    return list(z["frames"]), json.loads(str(z["meta"]))


def build_store(split: str = "train", readers: int = 16):
    src = os.path.join(paths.ALFRED_RENDERS, split)
    dst = os.path.join(STORE, split)
    os.makedirs(dst, exist_ok=True)
    if os.path.exists(os.path.join(dst, ".complete")):
        os.remove(os.path.join(dst, ".complete"))
    files = sorted(f for f in os.listdir(src) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    cols = {k: [] for k in ("traj", "t", "action", "high_idx", "mask_row")}
    masks, trajs, seg_lens = [], [], []
    excl = {"goal_not_satisfied": 0, "failed_actions": 0, "segment_mismatch": 0}
    steps_mismatch = 0   # annotations whose number of high_descs differs from the number of PDDL sub-goals (kept)
    off = [0]
    fb = open(os.path.join(dst, "frames.bin"), "wb")
    def loaded():   # parallel readers (the Drive mount serves ~10 MB/s per reader, Entry 30), bounded read-ahead
        with ThreadPoolExecutor(readers) as pool:
            for c in range(0, len(files), 8 * readers):
                yield from pool.map(lambda f: _load(os.path.join(src, f)), files[c:c + 8 * readers])

    for k, (frames, m) in enumerate(loaded()):
        if not m["replay_goal_satisfied"]:
            excl["goal_not_satisfied"] += 1; continue
        if m["replay_failed_actions"]:
            excl["failed_actions"] += 1; continue
        sg = expert_plan(m["high_pddl"])
        la = m["low_actions"]
        hi = [l["high_idx"] for l in la]
        if len(frames) != len(la) + 1 or (hi and (min(hi) < 0 or max(hi) >= len(sg))):
            excl["segment_mismatch"] += 1; continue
        ti = len(trajs)
        steps_mismatch += sum(1 for a in m["anns"] if len(a["steps"]) != len(sg))
        trajs.append({"name": files[k][:-4], "task_type": m["task_type"], "scene": m["scene"],
                      "goals": [a["goal"] for a in m["anns"]], "steps": [list(a["steps"]) for a in m["anns"]],
                      "subgoals": sg,
                      "frame0": len(off) - 1, "n_actions": len(la)})
        for t in range(len(la) + 1):
            fb.write(frames[t]); off.append(off[-1] + len(frames[t]))
            cols["traj"].append(ti); cols["t"].append(t)
            if t < len(la):
                act = la[t]["action"]
                cols["action"].append(ACTION_ID[act]); cols["high_idx"].append(hi[t])
                if act in INTERACT and "mask" in la[t]["args"]:
                    cols["mask_row"].append(len(masks))
                    masks.append(mask_to_grid(decompress_mask(la[t]["args"]["mask"])).astype(np.float16))
                else:
                    cols["mask_row"].append(-1)
            else:
                cols["action"].append(-1); cols["high_idx"].append(-1); cols["mask_row"].append(-1)
        seg_lens += [hi.count(j) for j in range(len(sg)) if hi.count(j)]
        if (k + 1) % 500 == 0:
            print(f"store {split}: {k + 1}/{len(files)} trajectories read, {len(off) - 1} frames", flush=True)
    fb.close()
    np.save(os.path.join(dst, "frames_off.npy"), np.asarray(off, np.int64))
    np.savez(os.path.join(dst, "arrays.npz"), **{k: np.asarray(v, np.int32) for k, v in cols.items()})
    np.save(os.path.join(dst, "masks.npy"), np.stack(masks) if masks else np.zeros((0, 16, 16), np.float16))
    json.dump(trajs, open(os.path.join(dst, "trajs.json"), "w"))
    sl = np.asarray(seg_lens)
    stats = {"split": split, "rendered_files": len(files), "trajectories": len(trajs), "frames": len(off) - 1,
             "interaction_masks": len(masks), "excluded": excl, "annotations_steps_mismatch": steps_mismatch,
             "segment_len": {"mean": float(sl.mean()), "p50": float(np.percentile(sl, 50)),
                             "p99": float(np.percentile(sl, 99)), "max": int(sl.max()),
                             "empty_segments": int(sum(len(t["subgoals"]) for t in trajs) - len(sl))}}
    json.dump(stats, open(os.path.join(dst, "stats.json"), "w"), indent=1)
    open(os.path.join(dst, ".complete"), "w").write(json.dumps({"trajectories": len(trajs), "frames": len(off) - 1}))
    print(f"store {split}: {json.dumps(stats)}", flush=True)


def build_samples(trajs: List[Dict], arr: Dict, text_mode: str, names: set = None):
    """-> list of (frame, traj, text_key, prev, action, done) with text_key = sub-goal index or -1 (goal)."""
    out = []
    for ti, tr in enumerate(trajs):
        if names is not None and tr["name"] not in names:
            continue
        f0, T = tr["frame0"], tr["n_actions"]
        acts = arr["action"][f0:f0 + T]
        hi = arr["high_idx"][f0:f0 + T]
        for t in range(T):
            prev = int(acts[t - 1]) if t > 0 else NO_ACTION
            out.append((f0 + t, ti, int(hi[t]) if text_mode == "subgoal" else -1, prev, int(acts[t]), 0))
        if text_mode == "subgoal":
            for j in range(len(tr["subgoals"])):
                ts = np.nonzero(hi == j)[0]
                if len(ts):
                    te = int(ts[-1])
                    out.append((f0 + te + 1, ti, j, int(acts[te]), -1, 1))
        elif T:
            out.append((f0 + T, ti, -1, int(acts[T - 1]), -1, 1))
    return out


class ALFREDDataset:
    def __init__(self, split: str = "train", text_mode: str = "subgoal", part: str = "training", seed: int = 0):
        assert text_mode in ("subgoal", "goal", "goal_steps") and part in ("training", "validation", "all")
        self.dir = os.path.join(STORE, split)
        self.trajs = json.load(open(os.path.join(self.dir, "trajs.json")))
        a = np.load(os.path.join(self.dir, "arrays.npz"))
        self.arr = {k: a[k] for k in a.files}
        self.masks = np.load(os.path.join(self.dir, "masks.npy"))
        allnames = [t["name"] for t in self.trajs]
        val = val_names(allnames)
        names = None if part == "all" else (val if part == "validation" else set(allnames) - val)
        self.text_mode = text_mode
        self.samples = build_samples(self.trajs, self.arr, text_mode, names)
        self.n_trajs = len(allnames) if names is None else len(names)
        self.rng = random.Random(seed)
        self._mm = None

    def __len__(self):
        return len(self.samples)

    def frame(self, i):
        from PIL import Image
        if self._mm is None:
            self._mm = (np.memmap(os.path.join(self.dir, "frames.bin"), dtype=np.uint8, mode="r"),
                        np.load(os.path.join(self.dir, "frames_off.npy")))
        mm, off = self._mm
        return np.array(Image.open(io.BytesIO(mm[off[i]:off[i + 1]].tobytes())).convert("RGB"))

    def __getitem__(self, j):
        f, ti, key, prev, act, done = self.samples[j]
        tr = self.trajs[ti]
        if key >= 0:
            text = tr["subgoals"][key]
        else:                       # flat baseline: one random annotation, in the D19 setting of this dataset
            k = self.rng.randrange(len(tr["goals"]))
            text = lang_text(tr["goals"][k], tr["steps"][k], "s" if self.text_mode == "goal_steps" else "g")
        mr = int(self.arr["mask_row"][f]) if act >= 0 else -1
        return {"frame": self.frame(f), "text": text, "prev": prev, "action": act, "done": float(done),
                "mask": self.masks[mr].astype(np.float32) if mr >= 0 else np.zeros((16, 16), np.float32),
                "has_mask": float(mr >= 0)}


def collate(items: List[Dict]) -> Dict:
    out = {"text": [it["text"] for it in items]}
    for k in items[0]:
        if k != "text":
            out[k] = np.stack([np.asarray(it[k]) for it in items])
    return out


if __name__ == "__main__":
    import sys
    build_store(sys.argv[1] if len(sys.argv) > 1 else "train")
