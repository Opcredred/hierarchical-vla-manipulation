"""Train the RLBench keyframe executor (or the flat single-module baseline) on PerAct-18 demos.

  --text-mode subgoal      executor (expert sub-goal text; hierarchical system)
  --text-mode instruction  flat baseline: the same network given the task's variation description
Validation: 5% of TRAINING episodes held out (by episode, fixed seed). The PerAct test episodes are reserved for
evaluation.
Augmentation (recipe r2, Entry 42): DrQ-style random shift as in the CALVIN executor recipe (train_executor.py:
replicate-pad + random crop, ~5% of the image: 6 px on the 128 px front and wrist images). The heatmap label moves
with the image content (patch / in-patch offset recomputed; the depth offset is unchanged), so labels stay exact.
Recipe r1 (the s0 checkpoints of Entry 38) had no augmentation, on the mistaken belief that shifts break the labels;
it fitted training episodes perfectly (patch accuracy 1.00) but reached only 0.63 on held-out episodes.
--coll-label kfm1 uses PerAct's ignore-collisions convention (flag of the step before the keyframe; r2).
Resumable: ckpt_last.pt every --resume-every steps (model + optimiser).
Usage (Windows): .venv\\Scripts\\python -m hvla.train.train_rlbench_executor --out runs/rlbench/executor_s0 --seed 0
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

from hvla.data.rlbench_dataset import RLBenchKeyframeDataset, collate
from hvla.models.rlbench_executor import RLBenchExecutor, RLBenchExecutorConfig, front_xyz, rlbench_executor_loss


def to_gpu(b, dev):
    f = torch.from_numpy(b["front"]).to(dev).permute(0, 3, 1, 2).float() / 255.0
    w = torch.from_numpy(b["wrist"]).to(dev).permute(0, 3, 1, 2).float() / 255.0
    t = {"patch": torch.from_numpy(b["patch"]).long().to(dev),
         "uv_offset": torch.from_numpy(b["uv_offset"]).float().to(dev),
         "depth_offset": torch.from_numpy(b["depth_offset"]).float().to(dev),
         "rot_bins": torch.from_numpy(b["rot_bins"]).long().to(dev),
         "open": torch.from_numpy(b["open"]).float().to(dev),
         "ignore_coll": torch.from_numpy(b["ignore_coll"]).float().to(dev),
         "done": torch.from_numpy(b["done"]).float().to(dev),
         "depth": torch.from_numpy(b["depth"]).float().to(dev), "d_target": torch.from_numpy(b["d_target"]).float().to(dev),
         "K": torch.from_numpy(b["K"]).double().to(dev), "E": torch.from_numpy(b["E"]).double().to(dev)}
    return f, w, torch.from_numpy(b["proprio"]).float().to(dev), t


def patch_center_depth_offset(t: dict, sx=None, sy=None):
    """r3 label: (target camera depth - observed depth at the centre pixel of the target's patch) / 0.1 m.
    sx, sy: the content shift applied by shift_front_and_labels (None = no shift); the centre pixel of the shifted
    patch is looked up in the ORIGINAL depth map at the shifted-back position (clamped = replicate padding)."""
    from hvla.data.rlbench_dataset import GRID, IMG, PATCH
    pu, pv = t["patch"] % GRID, t["patch"] // GRID
    cx, cy = pu * PATCH + PATCH // 2, pv * PATCH + PATCH // 2
    if sx is not None:
        cx, cy = cx - sx, cy - sy
    cx, cy = cx.clamp(0, IMG - 1), cy.clamp(0, IMG - 1)
    ar = torch.arange(cx.shape[0], device=cx.device)
    return dict(t, depth_offset=(t["d_target"] - t["depth"][ar, cy, cx]) / 0.1)


def shift_front_and_labels(f: torch.Tensor, w: torch.Tensor, t: dict, pad: int, extra: torch.Tensor = None):
    """Label-consistent DrQ shift: integer per-sample shift of the front image (heatmap labels shifted with it) and an
    independent shift of the wrist image (no pixel labels), as the CALVIN recipe shifts its static/gripper cameras."""
    from hvla.data.rlbench_dataset import GRID, IMG, PATCH
    import torch.nn.functional as F

    def crop(x, ox, oy):
        B, C, H, W = x.shape
        xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
        ar_h, ar_w = torch.arange(H, device=x.device), torch.arange(W, device=x.device)
        iy, ix = (oy[:, None] + ar_h)[:, :, None], (ox[:, None] + ar_w)[:, None, :]
        return xp[torch.arange(B, device=x.device)[:, None, None], :, iy, ix].permute(0, 3, 1, 2)

    B = f.shape[0]
    ox, oy = torch.randint(0, 2 * pad + 1, (2, B), device=f.device)
    f = crop(f, ox, oy)
    if extra is not None:                                    # e.g. the XYZ map (r4): same crop as the front image
        extra = crop(extra, ox, oy)
    w = crop(w, *torch.randint(0, 2 * pad + 1, (2, B), device=f.device))
    pu, pv = t["patch"] % GRID, t["patch"] // GRID
    u = ((pu + 0.5 + t["uv_offset"][:, 0]) * PATCH + (pad - ox)).clamp(0, IMG - 1e-3)
    v = ((pv + 0.5 + t["uv_offset"][:, 1]) * PATCH + (pad - oy)).clamp(0, IMG - 1e-3)
    npu, npv = torch.div(u, PATCH, rounding_mode="floor").long(), torch.div(v, PATCH, rounding_mode="floor").long()
    t = dict(t, patch=npv * GRID + npu,
             uv_offset=torch.stack([(u - (npu + 0.5) * PATCH) / PATCH, (v - (npv + 0.5) * PATCH) / PATCH], dim=-1),
             shift=(pad - ox, pad - oy))
    return (f, w, t) if extra is None else (f, w, t, extra)


def worker_init(wid):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random((torch.initial_seed() + wid) % (2 ** 31))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text-mode", default="subgoal", choices=["subgoal", "instruction"])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--vit-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--resume-every", type=int, default=1000)
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--split", default="train", help="store split to train on (test only for smoke tests)")
    ap.add_argument("--shift-pad", type=int, default=6, help="DrQ random-shift pad in pixels (0 = off, recipe r1)")
    ap.add_argument("--coll-label", default="kfm1", choices=["kf", "kfm1"], help="kf = recipe r1, kfm1 = PerAct's")
    ap.add_argument("--depth-ref", default="pixel", choices=["pixel", "patch_center"], help="pixel = r1/r2, patch_center = r3")
    ap.add_argument("--r4", action="store_true", help="recipe r4 (Entry 43): XYZ input, patch-conditioned rotation/gripper, "
                                                       "workspace-bounded decoding")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    cfg = RLBenchExecutorConfig(depth_ref=a.depth_ref, xyz_input=a.r4, patch_cond_heads=a.r4, decode_in_workspace=a.r4)
    json.dump({"args": vars(a), "model": json.loads(cfg.to_json())}, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "train.log"), "a")

    def P(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    full = RLBenchKeyframeDataset(a.split, a.text_mode, seed=a.seed, coll_label=a.coll_label)
    eps = sorted({(m["task"], m["episode"]) for m in full.meta})
    val_eps = set(random.Random(1234).sample(eps, max(1, len(eps) // 20)))
    tr_idx = [i for i, m in enumerate(full.meta) if (m["task"], m["episode"]) not in val_eps]
    va_idx = [i for i, m in enumerate(full.meta) if (m["task"], m["episode"]) in val_eps]
    train_ds = RLBenchKeyframeDataset(a.split, a.text_mode, tr_idx, seed=a.seed, coll_label=a.coll_label)
    val_ds = RLBenchKeyframeDataset(a.split, a.text_mode, va_idx, seed=a.seed, coll_label=a.coll_label)
    P(f"transitions: train {len(train_ds)} ({len(eps) - len(val_eps)} episodes), val {len(val_ds)} ({len(val_eps)} episodes)")
    dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate,
                    worker_init_fn=worker_init, persistent_workers=a.workers > 0, drop_last=True,
                    prefetch_factor=4 if a.workers > 0 else None)
    model = RLBenchExecutor(cfg).to(dev)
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
        f, w, pr, tg = to_gpu(b, dev)
        xyz = front_xyz(tg["depth"], tg["K"], tg["E"]) if cfg.xyz_input else None
        if a.shift_pad > 0:
            f, w, tg, *rest = shift_front_and_labels(f, w, tg, a.shift_pad, extra=xyz)
            xyz = rest[0] if rest else None
        if a.depth_ref == "patch_center":
            tg = patch_center_depth_offset(tg, *(tg.get("shift") or (None, None)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(f, w, pr, b["text"], xyz=xyz, patch_idx=tg["patch"] if cfg.patch_cond_heads else None)
        L = rlbench_executor_loss({k: v.float() for k, v in out.items()}, tg)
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
            model.eval(); acc = {"patch_acc": [], "rot_acc": []}; vl = []
            with torch.no_grad():
                for i in range(0, min(len(val_ds), 1024), a.batch):
                    vb = collate([val_ds[j] for j in range(i, min(i + a.batch, len(val_ds)))])
                    f, w, pr, tg = to_gpu(vb, dev)
                    if a.depth_ref == "patch_center":
                        tg = patch_center_depth_offset(tg)
                    xyz = front_xyz(tg["depth"], tg["K"], tg["E"]) if cfg.xyz_input else None
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(f, w, pr, vb["text"], xyz=xyz, patch_idx=tg["patch"] if cfg.patch_cond_heads else None)
                    out = {k: v.float() for k, v in out.items()}
                    vl.append(float(rlbench_executor_loss(out, tg)["loss"]))
                    acc["patch_acc"].append(float((out["heat_logits"].argmax(-1) == tg["patch"]).float().mean()))
                    acc["rot_acc"].append(float((out["rot_logits"].argmax(-1) == tg["rot_bins"]).all(-1).float().mean()))
            rec = {"split": "val", "step": step, "loss": float(np.mean(vl)), **{k: float(np.mean(v)) for k, v in acc.items()}}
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
