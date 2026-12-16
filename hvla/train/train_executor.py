"""Train the CALVIN executor (hvla.models.executor.Executor) on language-annotated windows.

Usage (Windows, repo root):
  .venv\\Scripts\\python -m hvla.train.train_executor --split task_D_D --out runs/calvin/executor_D_s0 --seed 0
Key options: --steps, --batch-windows (windows per batch) x --k (timesteps per window) = batch size,
--pilot N (run N steps, report throughput/memory, exit).

Outputs in --out: config.json (all args + model config), metrics.jsonl (train/val losses),
ckpt_<step>.pt and ckpt_last.pt (model state_dict + step), train.log.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from hvla import paths
from hvla.data.calvin_dataset import CalvinWindowDataset, collate
from hvla.models.executor import Executor, ExecutorConfig, executor_loss


def random_shift(x: torch.Tensor, pad: int) -> torch.Tensor:
    """DrQ-style augmentation: replicate-pad by `pad` then random crop back (per sample)."""
    if pad <= 0:
        return x
    B, C, H, W = x.shape
    x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    eps = 1.0 / (H + 2 * pad)
    ar = torch.linspace(-1.0 + eps, 1.0 - eps, H + 2 * pad, device=x.device)[:H]
    ar = ar.unsqueeze(0).repeat(H, 1).unsqueeze(2)
    base = torch.cat([ar, ar.transpose(1, 0)], dim=2).unsqueeze(0).repeat(B, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, size=(B, 1, 1, 2), device=x.device, dtype=x.dtype) * (2.0 / (H + 2 * pad))
    return F.grid_sample(x, base + shift, padding_mode="zeros", align_corners=False)


def to_gpu(batch, device, train):
    st = torch.from_numpy(batch["static"]).to(device).permute(0, 3, 1, 2).float() / 255.0
    gr = torch.from_numpy(batch["gripper"]).to(device).permute(0, 3, 1, 2).float() / 255.0
    if train:
        st, gr = random_shift(st, 10), random_shift(gr, 4)
    g = {k: torch.from_numpy(batch[k]).to(device) for k in ("proprio", "actions", "action_mask", "done", "done_mask")}
    return st, gr, g


def worker_init(wid):
    info = torch.utils.data.get_worker_info()
    seed = (torch.initial_seed() + wid) % (2 ** 31)
    info.dataset.rng = random.Random(seed)
    np.random.seed(seed % (2 ** 32 - 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="task_D_D")
    ap.add_argument("--shards", default=paths.CALVIN_SHARDS, help="root with <split>/<part>/shard_*.npz")
    ap.add_argument("--labels", default=paths.CALVIN_LABELS)
    ap.add_argument("--meta", default=paths.CALVIN_META)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch-windows", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--vit-lr", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--canonical-prob", type=float, default=0.3)
    ap.add_argument("--frozen-blocks", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=10000, help="milestone checkpoint period")
    ap.add_argument("--resume-every", type=int, default=1000, help="resume checkpoint (model+optimizer) period")
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--text-mode", default="subgoal", choices=["subgoal", "compound"],
                    help="subgoal = executor; compound = flat executor-only baseline for protocol P2")
    ap.add_argument("--compound-dir", default=paths.CALVIN_PLANNER)
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    cfg = ExecutorConfig(frozen_blocks=a.frozen_blocks)
    json.dump({"args": vars(a), "model": json.loads(cfg.to_json())}, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "train.log"), "a")

    def P(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True); log.write(s + "\n"); log.flush()

    mk = lambda part, mode, k: CalvinWindowDataset(
        os.path.join(a.shards, a.split, part), os.path.join(a.labels, f"{a.split}_{part}_labels.npz"),
        os.path.join(a.meta, a.split, part), k_per_window=k, chunk=cfg.chunk, text_mode=mode,
        canonical_prob=a.canonical_prob, seed=a.seed,
        compound_jsonl=os.path.join(a.compound_dir, f"{a.split}_{part}.jsonl"))
    train_ds = mk("training", a.text_mode, a.k)
    val_ds = mk("validation", "compound" if a.text_mode == "compound" else "fixed", 2)
    if a.text_mode == "compound":
        P(f"compound instructions available for {len(train_ds.compound)}/{len(train_ds)} training windows")
    P(f"train windows {len(train_ds)}, val windows {len(val_ds)}, batch = {a.batch_windows} x {a.k}")
    dl = DataLoader(train_ds, batch_size=a.batch_windows, shuffle=True, num_workers=a.workers, collate_fn=collate,
                    worker_init_fn=worker_init, persistent_workers=a.workers > 0, drop_last=True,
                    prefetch_factor=4 if a.workers > 0 else None)
    val_rng = random.Random(1234)
    val_windows = val_rng.sample(range(len(val_ds)), min(256, len(val_ds)))

    model = Executor(cfg).to(dev)
    vit_params = [p for p in model.vit.parameters() if p.requires_grad]
    other = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("vit.")]
    P(f"trainable params: vit {sum(p.numel() for p in vit_params) / 1e6:.1f}M, other {sum(p.numel() for p in other) / 1e6:.1f}M")
    opt = torch.optim.AdamW([{"params": vit_params, "lr": a.vit_lr}, {"params": other, "lr": a.lr}], weight_decay=a.wd)
    base_lrs = [a.vit_lr, a.lr]
    total = a.pilot or a.steps

    def lr_scale(step):
        if step < a.warmup:
            return (step + 1) / a.warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - a.warmup) / max(1, total - a.warmup))))

    step, t0, t_last = 0, time.time(), time.time()
    start_ckpt = os.path.join(a.out, "ckpt_last.pt")
    if os.path.exists(start_ckpt) and not a.pilot:
        ck = torch.load(start_ckpt, map_location="cpu")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        P(f"resumed from step {step}")
    metrics = open(os.path.join(a.out, "metrics.jsonl"), "a")
    model.train()
    it = iter(dl)
    run = {}
    while step < total:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * lr_scale(step)
        st, gr, g = to_gpu(batch, dev, train=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(st, gr, g["proprio"], batch["text"])
        losses = executor_loss({k: v.float() for k, v in out.items()}, g["actions"], g["action_mask"], g["done"], g["done_mask"])
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in losses.items():
            run[k] = run.get(k, 0.0) + float(v)
        if step % 100 == 0 or step == total:
            dt = time.time() - t_last; t_last = time.time()
            n = 100 if step % 100 == 0 else (step % 100)
            rec = {"step": step, **{k: v / n for k, v in run.items()}, "samples_per_s": n * a.batch_windows * a.k / dt,
                   "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "lr": opt.param_groups[1]["lr"]}
            run = {}
            P(json.dumps(rec)); metrics.write(json.dumps({"split": "train", **rec}) + "\n"); metrics.flush()
        if (step % a.val_every == 0 or step == total) and not a.pilot:
            model.eval(); vl = {}
            with torch.no_grad():
                for i in range(0, len(val_windows), a.batch_windows):
                    vb = collate([val_ds[w] for w in val_windows[i:i + a.batch_windows]])
                    st, gr, g = to_gpu(vb, dev, train=False)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(st, gr, g["proprio"], vb["text"])
                    lv = executor_loss({k: v.float() for k, v in out.items()}, g["actions"], g["action_mask"], g["done"], g["done_mask"])
                    for k, v in lv.items():
                        vl[k] = vl.get(k, []) + [float(v)]
            rec = {"step": step, **{k: float(np.mean(v)) for k, v in vl.items()}}
            P("VAL " + json.dumps(rec)); metrics.write(json.dumps({"split": "val", **rec}) + "\n"); metrics.flush()
            model.train()
        if (step % a.resume_every == 0 or step % a.save_every == 0 or step == total) and not a.pilot:
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "config": cfg.to_json()}
            torch.save(ck, os.path.join(a.out, "ckpt_last.pt.tmp")); os.replace(os.path.join(a.out, "ckpt_last.pt.tmp"), start_ckpt)
        if (step % a.save_every == 0 or step == total) and not a.pilot:
            torch.save({"model": model.state_dict(), "step": step, "config": cfg.to_json()}, os.path.join(a.out, f"ckpt_{step}.pt"))
            P(f"saved checkpoint at step {step}")
    P(f"done: {step} steps in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    sys.exit(main())
