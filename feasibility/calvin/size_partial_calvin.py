"""Size a *partial* CALVIN download without downloading the full split zip.

The CALVIN server supports HTTP range requests, so `remotezip` can read the zip's central
directory and extract single members. For a split (default task_D_D) this script:
  1. lists members and total/average frame-file sizes,
  2. extracts only training+validation lang_annotations/auto_lang_ann.npy,
  3. counts unique frames covered by language-annotated windows (the only frames used
     by language-conditioned policies), and estimates download volume.
Run (Windows venv):  .venv\\Scripts\\python feasibility\\calvin\\size_partial_calvin.py task_D_D
"""
import io
import sys
from collections import Counter

import numpy as np
from remotezip import RemoteZip

split = sys.argv[1] if len(sys.argv) > 1 else "task_D_D"
url = f"http://calvin.cs.uni-freiburg.de/dataset/{split}.zip"
with RemoteZip(url) as z:
    infos = z.infolist()
    print(f"{split}: {len(infos)} zip members")
    frames = {i.filename: i for i in infos if i.filename.endswith(".npz") and "/episode_" in i.filename}
    by_dir = Counter(n.split("/")[-2] for n in frames)
    print("frame files per split dir:", dict(by_dir))
    sizes = np.array([i.compress_size for i in frames.values()])
    print(f"frame files: {len(sizes)}, total {sizes.sum() / 1e9:.1f} GB compressed, "
          f"mean {sizes.mean() / 1e3:.0f} KB")
    for part in ("training", "validation"):
        ann_name = [n for n in z.namelist() if n.endswith(f"{part}/lang_annotations/auto_lang_ann.npy")]
        if not ann_name:
            print(part, "no annotation file found"); continue
        ann = np.load(io.BytesIO(z.read(ann_name[0])), allow_pickle=True).item()
        idx = ann["info"]["indx"]
        uniq = set()
        for s, e in idx:
            uniq.update(range(s, e + 1))
        tasks = Counter(ann["language"]["task"])
        print(f"[{part}] annotated windows: {len(idx)} | unique frames in windows: {len(uniq)} | "
              f"tasks: {len(tasks)} | est. download {len(uniq) * sizes.mean() / 1e9:.1f} GB "
              f"(~{len(uniq) * sizes.mean() / 11e6 / 3600:.1f} h at 11 MB/s)")
        out = f"D:/VLA-/data/calvin/{split}_{part}_auto_lang_ann.npy"
        np.save(out, ann, allow_pickle=True)
        print("  saved annotation index ->", out)
