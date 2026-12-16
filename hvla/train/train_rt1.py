"""Train the RT-1 reimplementation (hvla.models.rt1) on CALVIN, a direct single-module baseline.

Same data and instruction distribution as the other single-module baselines (compound mode: the
composed/real chains incl. single-task instructions, approved A3/B1-B7), 6-frame static-camera
history, USE language embeddings looked up from data/calvin/use_embeddings.npz (missing strings are an
error, never silently replaced). Optimiser follows RT-1's official config (Adam, lr 1e-4).

Usage (Windows): .venv\\Scripts\\python -m hvla.train.train_rt1 --split task_D_D --out runs/calvin/rt1_D_s0 --seed 0
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from hvla import paths
from hvla.data.calvin_dataset import CalvinHistoryDataset
from hvla.models.rt1 import RT1, RT1Config
from hvla.train.train_executor import worker_init


def collate(items):
    return {"static": np.concatenate([it["static"] for it in items]),
            "actions": np.concatenate([it["actions"] for it in items]),
            "text": [t for it in items for t in it["text"]]}


class USE:
    def __init__(self, path=paths.CALVIN_USE):
        d = np.load(path)
        self.row = {str(s): i for i, s in enumerate(d["strings"])}
        self.emb = torch.from_numpy(d["emb"])

    def __call__(self, texts, device):
        try:
            idx = [self.row[t] for t in texts]
        except KeyError as e:
            raise KeyError(f"no USE embedding for {e}; re-run hvla/tools/use_embeddings.py") from None
        return self.emb[idx].to(device)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="task_D_D")
    ap.add_argument("--shards", default=paths.CALVIN_SHARDS)
    ap.add_argument("--labels", default=paths.CALVIN_LABELS)
    ap.add_argument("--meta", default=paths.CALVIN_META)
    ap.add_argument("--compound-dir", default=paths.CALVIN_PLANNER)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch-windows", type=int, default=2, help="windows per micro-batch")
    ap.add_argument("--k", type=int, default=2, help="sequences per window")
    ap.add_argument("--accum", type=int, default=4,
                    help="gradient accumulation: effective batch = batch-windows*k*accum sequences (6 GB VRAM limit)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=10000, help="milestone checkpoint period")
    ap.add_argument("--resume-every", type=int, default=1000, help="resume checkpoint (model+optimizer) period")
    ap.add_argument("--pilot", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    cfg = RT1Config()
    json.dump({"args": vars(a), "model": cfg.__dict__}, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "train.log"), "a")

    def P(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    mk = lambda part, k: CalvinHistoryDataset(
        os.path.join(a.shards, a.split, part), os.path.join(a.labels, f"{a.split}_{part}_labels.npz"),
        os.path.join(a.meta, a.split, part), k_per_window=k, text_mode="compound", seed=a.seed,
        compound_jsonl=os.path.join(a.compound_dir, f"{a.split}_{part}.jsonl"), history=cfg.history)
    train_ds, val_ds = mk("training", a.k), mk("validation", 1)
    use = USE()
    dl = DataLoader(train_ds, batch_size=a.batch_windows, shuffle=True, num_workers=a.workers, collate_fn=collate,
                    worker_init_fn=worker_init, persistent_workers=a.workers > 0, drop_last=True,
                    prefetch_factor=4 if a.workers > 0 else None)
    model = RT1(cfg).to(dev)
    P(f"RT-1 params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M; train windows {len(train_ds)}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    total = a.pilot or a.steps
    step, t0, t_last, run = 0, time.time(), time.time(), []
    ck_path = os.path.join(a.out, "ckpt_last.pt")
    if os.path.exists(ck_path) and not a.pilot:
        ck = torch.load(ck_path, map_location="cpu"); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        P(f"resumed from step {step}")
    metrics = open(os.path.join(a.out, "metrics.jsonl"), "a")
    val_windows = random.Random(1234).sample(range(len(val_ds)), min(128, len(val_ds)))
    it = iter(dl)
    model.train()
    while step < total:
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl); b = next(it)
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for micro in range(a.accum):
            if micro > 0:
                try:
                    b = next(it)
                except StopIteration:
                    it = iter(dl); b = next(it)
            imgs = torch.from_numpy(b["static"]).to(dev).permute(0, 1, 4, 2, 3).float() / 255.0
            acts = torch.from_numpy(b["actions"]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.loss(imgs, use(b["text"], dev), acts, augment=True) / a.accum
            loss.backward()
            loss_acc += float(loss)
        loss = torch.tensor(loss_acc)
        opt.step()
        step += 1
        run.append(float(loss))
        if step % 100 == 0 or step == total:
            dt = time.time() - t_last; t_last = time.time()
            rec = {"split": "train", "step": step, "loss": float(np.mean(run)),
                   "seq_per_s": len(run) * a.batch_windows * a.k * a.accum / dt, "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
            run = []
            P(json.dumps(rec)); metrics.write(json.dumps(rec) + "\n"); metrics.flush()
        if (step % a.val_every == 0 or step == total) and not a.pilot:
            model.eval(); vl = []
            with torch.no_grad():
                for i in range(0, len(val_windows), a.batch_windows):
                    vb = collate([val_ds[w] for w in val_windows[i:i + a.batch_windows]])
                    imgs = torch.from_numpy(vb["static"]).to(dev).permute(0, 1, 4, 2, 3).float() / 255.0
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        vl.append(float(model.loss(imgs, use(vb["text"], dev), torch.from_numpy(vb["actions"]).to(dev), augment=False)))
            rec = {"split": "val", "step": step, "loss": float(np.mean(vl))}
            P("VAL " + json.dumps(rec)); metrics.write(json.dumps(rec) + "\n"); metrics.flush()
            model.train()
        if (step % a.resume_every == 0 or step % a.save_every == 0 or step == total) and not a.pilot:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "config": cfg.__dict__}, ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
        if (step % a.save_every == 0 or step == total) and not a.pilot:
            torch.save({"model": model.state_dict(), "step": step, "config": cfg.__dict__}, os.path.join(a.out, f"ckpt_{step}.pt"))
            P(f"saved checkpoint at step {step}")
    P(f"done: {step} steps in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    sys.exit(main())
