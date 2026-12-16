"""Train the ALFRED executor (or the flat single-module baseline) on the re-rendered ALFRED train trajectories.

  --text-mode subgoal   executor (expert PDDL sub-goal text; hierarchical system)
  --text-mode goal      flat baseline, D19 setting 'g': the same network given the goal only (task_desc)
  --text-mode goal_steps flat baseline, D19 setting 's': goal + the annotation's step-by-step instructions
The executor (sub-goal text) is shared by both D19 settings. Budget (D20): 40k steps x 64 each. Validation: 5% of
train trajectories held out (hvla.alfred.store.val_names); ALFRED's valid_seen / valid_unseen are reserved for
closed-loop evaluation.
Augmentation: DrQ-style random shift as in the approved CALVIN recipe (hvla/train/train_executor.py), label-consistent
(RESEARCH_LOG Entry 42: without it the RLBench executor overfit): the 300 px frame is replicate-padded by --shift-pad
(15 px = 5%) and randomly cropped back; the 16x16 soft interaction-mask label is translated by the same content shift
(bilinear, zeros outside), see shift_frame_and_mask. Resumable: ckpt_last.pt every --resume-every steps.
Usage (Colab): python3 -m hvla.train.train_alfred_executor --text-mode subgoal --out runs/alfred/executor_s0 --seed 0
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from hvla.alfred.store import ALFREDDataset, collate
from hvla.models.alfred_executor import ALFREDExecutor, ALFREDExecutorConfig, alfred_executor_loss


def to_gpu(b, dev):
    f = torch.from_numpy(b["frame"]).to(dev).permute(0, 3, 1, 2).float() / 255.0
    t = {"action": torch.from_numpy(b["action"]).long().to(dev), "mask": torch.from_numpy(b["mask"]).float().to(dev),
         "has_mask": torch.from_numpy(b["has_mask"]).float().to(dev), "done": torch.from_numpy(b["done"]).float().to(dev)}
    return f, torch.from_numpy(b["prev"]).long().to(dev), t


def shift_frame_and_mask(f: torch.Tensor, mask: torch.Tensor, pad: int):
    """f [B,3,H,W] in [0,1], mask [B,g,g] soft labels (area fraction of each cell covered by the target object).
    Integer per-sample content shift of up to +-pad pixels (replicate padding, as the CALVIN recipe); the mask grid
    is translated by the same shift in normalised coordinates, so the label keeps covering the object."""
    import torch.nn.functional as F
    B, _, H, W = f.shape
    ox, oy = torch.randint(0, 2 * pad + 1, (2, B), device=f.device)
    fp = F.pad(f, (pad, pad, pad, pad), mode="replicate")
    iy = (oy[:, None] + torch.arange(H, device=f.device))[:, :, None]
    ix = (ox[:, None] + torch.arange(W, device=f.device))[:, None, :]
    f = fp[torch.arange(B, device=f.device)[:, None, None], :, iy, ix].permute(0, 3, 1, 2)
    sx, sy = (pad - ox).float(), (pad - oy).float()               # content moves by (+sx, +sy) pixels
    theta = torch.zeros(B, 2, 3, device=f.device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    theta[:, 0, 2], theta[:, 1, 2] = -2.0 * sx / W, -2.0 * sy / H  # output(x) = input(x - shift)
    grid = F.affine_grid(theta, (B, 1) + tuple(mask.shape[1:]), align_corners=False)
    mask = F.grid_sample(mask[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
    return f, mask


def worker_init(wid):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random((torch.initial_seed() + wid) % (2 ** 31))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text-mode", default="subgoal", choices=["subgoal", "goal", "goal_steps"])
    ap.add_argument("--shift-pad", type=int, default=15, help="random-shift pad in pixels on the 300 px frame (0 = off)")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--vit-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--resume-every", type=int, default=1000)
    ap.add_argument("--pilot", type=int, default=0, help="run N steps without checkpoints (smoke tests)")
    ap.add_argument("--split", default="train")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    cfg = ALFREDExecutorConfig()
    json.dump({"args": vars(a), "model": json.loads(cfg.to_json())}, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "train.log"), "a")

    def P(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    train_ds = ALFREDDataset(a.split, a.text_mode, "training", seed=a.seed)
    val_ds = ALFREDDataset(a.split, a.text_mode, "validation", seed=a.seed)
    P(f"samples: train {len(train_ds)} ({train_ds.n_trajs} trajectories), val {len(val_ds)} ({val_ds.n_trajs} trajectories)")
    dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate,
                    worker_init_fn=worker_init, persistent_workers=a.workers > 0, drop_last=True,
                    prefetch_factor=4 if a.workers > 0 else None)
    model = ALFREDExecutor(cfg).to(dev)
    vit_p = [p for p in model.vit.parameters() if p.requires_grad]
    other = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("vit.")]
    opt = torch.optim.AdamW([{"params": vit_p, "lr": a.vit_lr}, {"params": other, "lr": a.lr}], weight_decay=0.05)
    base = [a.vit_lr, a.lr]
    total = a.pilot or a.steps
    step, t0, t_last, run = 0, time.time(), time.time(), {}
    ck_path = os.path.join(a.out, "ckpt_last.pt")
    if os.path.exists(ck_path) and not a.pilot:
        ck = torch.load(ck_path, map_location="cpu"); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        P(f"resumed from step {step}")
    metrics = open(os.path.join(a.out, "metrics.jsonl"), "a")
    val_idx = random.Random(0).sample(range(len(val_ds)), min(len(val_ds), 2048))
    it = iter(dl)
    model.train()
    while step < total:
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl); b = next(it)
        sc = (step + 1) / a.warmup if step < a.warmup else 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, total - a.warmup)))
        for g, bl in zip(opt.param_groups, base):
            g["lr"] = bl * sc
        f, pv, tg = to_gpu(b, dev)
        if a.shift_pad > 0:
            f, tg["mask"] = shift_frame_and_mask(f, tg["mask"], a.shift_pad)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(f, pv, b["text"])
        L = alfred_executor_loss({k: v.float() for k, v in out.items()}, tg)
        opt.zero_grad(set_to_none=True)
        L["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in L.items():
            run[k] = run.get(k, 0.0) + float(v)
        if step % 100 == 0 or step == total:
            n = 100 if step % 100 == 0 else step % 100
            dt = time.time() - t_last; t_last = time.time()
            rec = {"split": "train", "step": step, **{k: v / n for k, v in run.items()}, "samples_per_s": n * a.batch / dt,
                   "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
            run = {}
            P(json.dumps(rec)); metrics.write(json.dumps(rec) + "\n"); metrics.flush()
        if (step % a.val_every == 0 or step == total) and not a.pilot:
            model.eval(); vl = []; c = {"act_ok": 0, "act_n": 0, "done_ok": 0, "done_n": 0, "mask_hit": 0, "mask_n": 0}
            with torch.no_grad():
                for i in range(0, len(val_idx), a.batch):
                    vb = collate([val_ds[j] for j in val_idx[i:i + a.batch]])
                    f, pv, tg = to_gpu(vb, dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(f, pv, vb["text"])
                    out = {k: v.float() for k, v in out.items()}
                    vl.append(float(alfred_executor_loss(out, tg)["loss"]))
                    ha = tg["action"] >= 0
                    c["act_ok"] += int((out["action_logits"].argmax(-1) == tg["action"])[ha].sum()); c["act_n"] += int(ha.sum())
                    c["done_ok"] += int(((out["done_logit"] > 0).float() == tg["done"]).sum()); c["done_n"] += len(vb["text"])
                    hm = tg["has_mask"] > 0
                    if hm.any():   # the most confident mask cell lies on the target object
                        top = out["mask_logits"][hm].flatten(1).argmax(-1)
                        c["mask_hit"] += int((tg["mask"][hm].flatten(1).gather(1, top[:, None]) > 0).sum()); c["mask_n"] += int(hm.sum())
            rec = {"split": "val", "step": step, "loss": float(np.mean(vl)), "action_acc": c["act_ok"] / max(1, c["act_n"]),
                   "done_acc": c["done_ok"] / max(1, c["done_n"]), "mask_top_cell_hit": c["mask_hit"] / max(1, c["mask_n"])}
            P("VAL " + json.dumps(rec)); metrics.write(json.dumps(rec) + "\n"); metrics.flush()
            model.train()
        if (step % a.resume_every == 0 or step == total) and not a.pilot:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "config": cfg.to_json()}, ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
    if not a.pilot:
        torch.save({"model": model.state_dict(), "step": step, "config": cfg.to_json()}, os.path.join(a.out, f"ckpt_{step}.pt"))
    P(f"done: {step} steps in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    sys.exit(main())
