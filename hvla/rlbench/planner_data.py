"""RLBench planner supervision from the expert sub-goal breakdowns (Windows side, uses the memmap store).

For every transition in data/rlbench/store/<split> (input frame inside segment j of an episode):
  instruction      one of the episode's variation descriptions (RLBench's own language)
  memory_phrases   breakdown[:j]  (sub-goals already completed)
  target_phrases   breakdown[j:]  (remaining plan)
  frame            store index (the planner's visual prefix = frozen DINOv2 features of that front image)
Episodes whose demo did not fit its template were excluded at build time.
Output (the format the planner trainer reads for every benchmark):
  data/rlbench/planner/rlbench_{training,validation}.jsonl (+ _vis.npz), split BY EPISODE with the same
  held-out 5% as the executor trainer (hvla/train/train_rlbench_executor.py).
Run (Windows): .venv\\Scripts\\python -m hvla.rlbench.planner_data --split train
"""
import argparse
import io
import json
import os
import random

import numpy as np
import torch
from PIL import Image

from hvla import paths
from hvla.models.vision import ViTEncoder

ROOT = paths.PROJECT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    sdir = os.path.join(paths.RLBENCH_STORE, a.split)
    meta = json.load(open(os.path.join(sdir, "meta.json")))
    out_dir = paths.RLBENCH_PLANNER
    os.makedirs(out_dir, exist_ok=True)
    eps = sorted({(m["task"], m["episode"]) for m in meta})
    val_eps = set(random.Random(1234).sample(eps, max(1, len(eps) // 20)))
    fout = {part: open(os.path.join(out_dir, f"rlbench_{part}.jsonl"), "w") for part in ("training", "validation")}
    counts = {"training": 0, "validation": 0}
    for i, m in enumerate(meta):
        j = m["segment"]
        part = "validation" if (m["task"], m["episode"]) in val_eps else "training"
        rec = {"kind": "rlbench", "task": m["task"], "episode": m["episode"], "frame": i,
               "instruction": rng.choice(m["descriptions"]),
               "memory_phrases": m["breakdown"][:j], "target_phrases": m["breakdown"][j:]}
        fout[part].write(json.dumps(rec) + "\n")
        counts[part] += 1
    for f in fout.values():
        f.close()
    mm = np.memmap(os.path.join(sdir, "front_png.bin"), dtype=np.uint8, mode="r")
    off = np.load(os.path.join(sdir, "front_png_off.npy"))
    vit = ViTEncoder(frozen_blocks=12).cuda().eval()
    feats = np.zeros((len(meta), 17, vit.dim), dtype=np.float16)
    for s in range(0, len(meta), 64):
        imgs = np.stack([np.array(Image.open(io.BytesIO(mm[off[i]:off[i + 1]].tobytes())).convert("RGB"))
                         for i in range(s, min(s + 64, len(meta)))])
        x = torch.from_numpy(imgs).cuda().permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            feats[s:s + len(imgs)] = vit(x, 224, 4).float().cpu().numpy().astype(np.float16)
    for part in ("training", "validation"):   # both parts index the same store frames
        np.savez(os.path.join(out_dir, f"rlbench_{part}_vis.npz"), frames=np.arange(len(meta)), feats=feats)
    print(f"rlbench planner data ({a.split}): {counts}")


if __name__ == "__main__":
    main()
