"""Fine-tune the planner (hvla.models.planner.Planner) on composed CALVIN chains.

Data: data/calvin/planner/<split>_<part>.jsonl (hvla/calvin/compose_chains.py) plus the frozen visual
features <split>_<part>_vis.npz (hvla/data/planner_features.py).
Ablations (approved A2): --no-vision, --no-memory, --no-plan-tokens.

Usage (Windows):
  .venv\\Scripts\\python -m hvla.train.train_planner --split task_D_D --out runs/calvin/planner_full_D_s0 --seed 0
Outputs: config.json, metrics.jsonl (train loss; val loss + greedy-decode plan exact match and
first-sub-goal accuracy), ckpt_last.pt, train.log.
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

from hvla import paths
from hvla.data.calvin_dataset import task_phrase
from hvla.models.planner import Planner, PlannerConfig, format_source, format_target, parse_plan


def load_examples(planner_dir, split, part):
    """<planner_dir>/<split>_<part>.jsonl + _vis.npz. CALVIN examples carry task ids (memory/target);
    RLBench/ALFRED examples carry phrases directly (memory_phrases/target_phrases)."""
    ex = [json.loads(l) for l in open(os.path.join(planner_dir, f"{split}_{part}.jsonl"))]
    v = np.load(os.path.join(planner_dir, f"{split}_{part}_vis.npz"))
    row = {int(f): i for i, f in enumerate(v["frames"])}
    return ex, v["feats"], row


def _phrases(e, key):
    return e[f"{key}_phrases"] if f"{key}_phrases" in e else [task_phrase(t) for t in e[key]]


def make_batch(exs, feats, row, cfg, device):
    src = [format_source(e["instruction"], _phrases(e, "memory"), cfg.use_memory) for e in exs]
    tgt = [format_target(_phrases(e, "target"), cfg.plan_tokens) for e in exs]
    vis = torch.from_numpy(np.stack([feats[row[e["frame"]]] for e in exs]).astype(np.float32)).to(device) \
        if cfg.use_vision else None
    return src, tgt, vis


def evaluate(model, cfg, val, feats, row, device, n_loss=1024, n_gen=512, bs=32):
    rng = random.Random(0)
    model.eval()
    sub = rng.sample(val, min(n_loss, len(val)))
    losses = []
    with torch.no_grad():
        for i in range(0, len(sub), bs):
            s, t, v = make_batch(sub[i:i + bs], feats, row, cfg, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                losses.append(float(model(s, t, v)))
        gen = sub[:n_gen]
        exact = first = 0
        for i in range(0, len(gen), bs):
            chunk = gen[i:i + bs]
            s, _, v = make_batch(chunk, feats, row, cfg, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outs = model.generate(s, v)
            for e, o in zip(chunk, outs):
                pred = parse_plan(o, cfg.plan_tokens)
                gt = _phrases(e, "target")
                exact += int(pred == gt)
                first += int((pred[:1] == gt[:1]))
    model.train()
    return {"val_loss": float(np.mean(losses)), "plan_exact": exact / len(gen), "first_subgoal_acc": first / len(gen)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="task_D_D", help="data prefix: task_D_D | task_ABC_D | rlbench | alfred")
    ap.add_argument("--train-part", default="training")
    ap.add_argument("--val-part", default="validation")
    ap.add_argument("--planner-dir", default=paths.CALVIN_PLANNER)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--vis-lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--no-plan-tokens", action="store_true")
    ap.add_argument("--t5", default="google/flan-t5-base")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--save-every", type=int, default=250, help="resume checkpoint period (steps)")
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--max-src-len", type=int, default=192, help="T5 source cap (tokens); ALFRED 's' needs more")
    ap.add_argument("--max-tgt-len", type=int, default=80, help="T5 target cap = decoding cap; ALFRED needs more")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cpu" if a.cpu else "cuda")
    cfg = PlannerConfig(t5_name=a.t5, use_vision=not a.no_vision, use_memory=not a.no_memory,
                        plan_tokens=not a.no_plan_tokens, max_src_len=a.max_src_len, max_tgt_len=a.max_tgt_len)
    json.dump({"args": vars(a), "model": json.loads(cfg.to_json())}, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "train.log"), "a")

    def P(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    train, tf, trow = load_examples(a.planner_dir, a.split, a.train_part)
    val, vf, vrow = load_examples(a.planner_dir, a.split, a.val_part)
    P(f"train examples {len(train)}, val examples {len(val)}; cfg {cfg}")
    model = Planner(cfg).to(device)
    vis_params = list(model.vis_proj.parameters()) + [model.vis_pos]
    t5_params = list(model.t5.parameters())
    # Adafactor (the standard T5 fine-tuning optimiser): factored second moments keep optimiser memory
    # tiny. AdamW needed ~10 GB here, over the 6 GB card, which forced WDDM paging at 0.12 it/s.
    from transformers.optimization import Adafactor
    opt = Adafactor([{"params": t5_params, "lr": a.lr}, {"params": vis_params, "lr": a.vis_lr}],
                    scale_parameter=False, relative_step=False, warmup_init=False, weight_decay=0.0)
    base = [a.lr, a.vis_lr]
    if a.grad_ckpt:
        model.t5.gradient_checkpointing_enable()
    steps_per_epoch = len(train) // a.batch
    total = a.max_steps or int(a.epochs * steps_per_epoch)
    metrics = open(os.path.join(a.out, "metrics.jsonl"), "a")
    step, t0, run = 0, time.time(), []
    order = []
    resume = os.path.join(a.out, "resume.pt")
    if os.path.exists(resume) and not a.max_steps:
        ck = torch.load(resume, map_location="cpu")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        random.setstate(ck["py_rng"]); order = ck["order"]
        P(f"resumed from step {step}")
    model.train()
    while step < total:
        if not order:
            order = list(range(len(train))); random.shuffle(order)
        idx = [order.pop() for _ in range(min(a.batch, len(order)))]
        scale = (step + 1) / a.warmup if step < a.warmup else 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, total - a.warmup)))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * scale
        s, t, v = make_batch([train[i] for i in idx], tf, trow, cfg, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(s, t, v)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        run.append(float(loss))
        if step % 50 == 0 or step == total:
            rec = {"split": "train", "step": step, "loss": float(np.mean(run)), "it_per_s": step / (time.time() - t0),
                   "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0}
            run = []
            P(json.dumps(rec)); metrics.write(json.dumps(rec) + "\n"); metrics.flush()
        if step % a.save_every == 0 and step < total and not a.max_steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "py_rng": random.getstate(), "order": order}, resume + ".tmp")
            os.replace(resume + ".tmp", resume)
        if step % a.eval_every == 0 or step == total:
            ev = evaluate(model, cfg, val, vf, vrow, device, n_loss=64 if a.max_steps else 1024, n_gen=16 if a.max_steps else 512)
            rec = {"split": "val", "step": step, **ev}
            P("VAL " + json.dumps(rec)); metrics.write(json.dumps(rec) + "\n"); metrics.flush()
    torch.save({"model": model.state_dict(), "config": cfg.to_json(), "step": step, "tokenizer_len": len(model.tok)},
               os.path.join(a.out, "ckpt_last.pt"))
    if os.path.exists(resume):
        os.remove(resume)  # final checkpoint written; the resume state is no longer needed
    P(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
