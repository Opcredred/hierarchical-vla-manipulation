"""Precompute Universal Sentence Encoder (USE v4) embeddings for every instruction string RT-1 can see.

RT-1 conditions on USE sentence embeddings (512-d). USE is a TensorFlow-Hub model, so the embeddings
are computed once, offline, on CPU in a separate TF venv (D:\\VLA-\\.venv_tf). Our PyTorch RT-1 then
looks them up by string.

Strings covered: CALVIN training phrasings (new_playtable.yaml), canonical sub-goal phrases, validation
sentences, all window annotations (D->D, ABC->D; train + val), all composed/real chain instructions for
the planner/flat training data, and the 1000 official P2 compound instructions.
Output: data/calvin/use_embeddings.npz {strings: str[N], emb: float32[N,512]}; existing entries are kept.
Run: D:\\VLA-\\.venv_tf\\Scripts\\python D:\\VLA-\\hvla\\tools\\use_embeddings.py
"""
import glob
import json
import os

import numpy as np
import yaml

ROOT = "D:/VLA-"
OUT = f"{ROOT}/data/calvin/use_embeddings.npz"


def collect():
    s = set()
    tr = yaml.safe_load(open(f"{ROOT}/third_party/calvin/calvin_models/conf/annotations/new_playtable.yaml"))
    for task, ph in tr.items():
        s.update(ph)
        s.add(task.replace("_", " "))                       # canonical sub-goal phrase
    ev = json.load(open(f"{ROOT}/data/calvin/official_eval_chains.json"))
    for v in ev["val_annotations"].values():
        s.update(v)
    s.update(c["p2_instruction"] for c in ev["chains"])
    for p in glob.glob(f"{ROOT}/data/calvin/labels/*_labels.npz"):
        s.update(str(a) for a in np.load(p)["ann"])
    for p in glob.glob(f"{ROOT}/data/calvin/planner/*.jsonl"):
        for line in open(p):
            s.add(json.loads(line)["instruction"])
    return sorted(s)


def main():
    import tensorflow_hub as hub
    strings = collect()
    have = {}
    if os.path.exists(OUT):
        d = np.load(OUT)
        have = {str(k): v for k, v in zip(d["strings"], d["emb"])}
    todo = [t for t in strings if t not in have]
    print(f"{len(strings)} strings, {len(todo)} new", flush=True)
    if todo:
        use = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
        for i in range(0, len(todo), 512):
            emb = use(todo[i:i + 512]).numpy()
            have.update(zip(todo[i:i + 512], emb))
            print(f"  {i + len(emb)}/{len(todo)}", flush=True)
    keys = sorted(have)
    np.savez(OUT, strings=np.array(keys), emb=np.stack([have[k] for k in keys]).astype(np.float32))
    print(f"saved {OUT}: {len(keys)} embeddings")


if __name__ == "__main__":
    main()
