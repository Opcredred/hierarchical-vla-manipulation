"""ALFRED planner supervision from the expert PDDL plans (reads the ALFRED store, hvla/alfred/store.py).

A planner call happens at t = 0 and whenever the executor reports a sub-goal done, so for every trajectory and
every sub-goal j we emit one example per annotation:
  instruction      D19 setting --lang g: the annotation's goal (task_desc); --lang s: task_desc + its high_descs
                   (hvla.alfred.common.lang_text). Targets and frames are identical in both settings
  memory_phrases   subgoals[:j]           (completed so far)
  target_phrases   subgoals[j:]           (remaining plan; [] after the last sub-goal -> "[END]")
  frame            store frame at which that call happens: the first frame of segment j (for j = 0 the initial
                   frame; after the last sub-goal the final frame)
Visual prefix = frozen DINOv2 features (CLS + 4x4) of that frame, as for CALVIN / RLBench.
Output (the planner trainer's format): <ALFRED_PLANNER>/alfred_<lang>_{training,validation}.jsonl + _vis.npz
(train_planner --split alfred_<lang>), split by trajectory with the executor's held-out 5%
(hvla.alfred.store.val_names).
Run (Colab): python3 -m hvla.alfred.planner_data --lang g   (and --lang s)
"""
import argparse
import io
import json
import os

import numpy as np
import torch
from PIL import Image

from hvla import paths
from hvla.alfred.common import LANGS, lang_text
from hvla.alfred.store import STORE, val_names
from hvla.models.vision import ViTEncoder

OUT = os.path.join(paths.DATA, "alfred", "planner")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--lang", default="g", choices=LANGS, help="D19 language setting")
    a = ap.parse_args()
    sdir = os.path.join(STORE, a.split)
    trajs = json.load(open(os.path.join(sdir, "trajs.json")))
    hi_all = np.load(os.path.join(sdir, "arrays.npz"))["high_idx"]
    val = val_names([t["name"] for t in trajs])
    os.makedirs(a.out, exist_ok=True)
    prefix = f"alfred_{a.lang}"
    fout = {p: open(os.path.join(a.out, f"{prefix}_{p}.jsonl.tmp"), "w") for p in ("training", "validation")}
    counts, part_frames = {"training": 0, "validation": 0}, {"training": set(), "validation": set()}
    for tr in trajs:
        part = "validation" if tr["name"] in val else "training"
        f0, T, sg = tr["frame0"], tr["n_actions"], tr["subgoals"]
        hi = hi_all[f0:f0 + T]
        for j in range(len(sg) + 1):
            if j == len(sg):
                fr = f0 + T
            else:
                ts = np.nonzero(hi == j)[0]
                if not len(ts):
                    continue        # sub-goal without low actions: no frame at which the executor would finish it
                fr = f0 + int(ts[0])
            part_frames[part].add(fr)
            for g, st in zip(tr["goals"], tr["steps"]):
                rec = {"kind": "alfred", "lang": a.lang, "traj": tr["name"], "task_type": tr["task_type"], "frame": fr,
                       "instruction": lang_text(g, st, a.lang), "memory_phrases": sg[:j], "target_phrases": sg[j:]}
                fout[part].write(json.dumps(rec) + "\n")
                counts[part] += 1
    for p, f in fout.items():
        f.close()
        os.replace(os.path.join(a.out, f"{prefix}_{p}.jsonl.tmp"), os.path.join(a.out, f"{prefix}_{p}.jsonl"))
    frames = sorted(part_frames["training"] | part_frames["validation"])
    mm = np.memmap(os.path.join(sdir, "frames.bin"), dtype=np.uint8, mode="r")
    off = np.load(os.path.join(sdir, "frames_off.npy"))
    vit = ViTEncoder(frozen_blocks=12).cuda().eval()
    feats = np.zeros((len(frames), 17, vit.dim), dtype=np.float16)
    for s in range(0, len(frames), 64):
        chunk = frames[s:s + 64]
        imgs = np.stack([np.array(Image.open(io.BytesIO(mm[off[i]:off[i + 1]].tobytes())).convert("RGB")) for i in chunk])
        x = torch.from_numpy(imgs).cuda().permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            feats[s:s + len(chunk)] = vit(x, 224, 4).float().cpu().numpy().astype(np.float16)
    row = {f: i for i, f in enumerate(frames)}
    for part in ("training", "validation"):
        fr = sorted(part_frames[part])
        # written last: the orchestrator's done artefact is <prefix>_validation_vis.npz
        np.savez(os.path.join(a.out, f"{prefix}_{part}_vis.tmp.npz"), frames=np.asarray(fr), feats=feats[[row[f] for f in fr]])
        os.replace(os.path.join(a.out, f"{prefix}_{part}_vis.tmp.npz"), os.path.join(a.out, f"{prefix}_{part}_vis.npz"))
    print(f"alfred planner data ({a.split}, lang {a.lang}): {counts}, {len(frames)} frames")


if __name__ == "__main__":
    main()
