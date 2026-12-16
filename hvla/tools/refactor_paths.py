"""One-off refactor (2026-09-25): replace hard-coded laptop paths with names from hvla/paths.py (decision D12).
Every replacement must match exactly once (asserted); files get `from hvla import paths` added.
"""
import re

R = "D:/VLA-/hvla/"
EDITS = {
    "data/planner_features.py": [
        ('ap.add_argument("--shards", default="D:/VLA-/data/calvin/shards")', 'ap.add_argument("--shards", default=paths.CALVIN_SHARDS)'),
        ('ap.add_argument("--planner-dir", default="D:/VLA-/data/calvin/planner")', 'ap.add_argument("--planner-dir", default=paths.CALVIN_PLANNER)'),
    ],
    "eval/calvin_eval.py": [('META = "/mnt/d/VLA-/data/calvin/fetch_state/meta"', 'META = paths.CALVIN_META')],
    "data/calvin_dataset.py": [(
        'CALVIN_ANN_YAML = os.environ.get(\n    "CALVIN_TRAIN_ANN", "D:/VLA-/third_party/calvin/calvin_models/conf/annotations/new_playtable.yaml")',
        'CALVIN_ANN_YAML = os.environ.get("CALVIN_TRAIN_ANN", paths.CALVIN_TRAIN_ANN)')],
    "data/calvin_shards.py": [
        ("Directory layout (root is usually E:/VLA-DATASET/calvin):", "Directory layout (root = hvla.paths.CALVIN_ARCHIVE, hot copy = hvla.paths.CALVIN_SHARDS):"),
        ('>>> idx = CalvinShardIndex("E:/VLA-DATASET/calvin/task_D_D/training")', '>>> idx = CalvinShardIndex(os.path.join(paths.CALVIN_SHARDS, "task_D_D", "training"))'),
    ],
    "eval/calvin_vec_eval.py": [('use_path="/mnt/d/VLA-/data/calvin/use_embeddings.npz"', 'use_path=paths.CALVIN_USE')],
    "data/rlbench_dataset.py": [('ROOT = os.environ.get("HVLA_ROOT", "D:/VLA-")', 'ROOT = paths.PROJECT')],
    "data/calvin_fetch.py": [
        ("--out E:/VLA-DATASET/calvin --workers 4", "--workers 4           # output: hvla.paths.CALVIN_ARCHIVE"),
        ("--out E:/VLA-DATASET/calvin --limit-shards 2", "--limit-shards 2"),
        ("--out E:/VLA-DATASET/calvin --verify", "--verify"),
        ('ap.add_argument("--out", default="E:/VLA-DATASET/calvin")', 'ap.add_argument("--out", default=paths.CALVIN_ARCHIVE)'),
        ('ap.add_argument("--state-dir", default="D:/VLA-/data/calvin/fetch_state",', 'ap.add_argument("--state-dir", default=paths.CALVIN_FETCH_STATE,'),
    ],
    "eval/rlbench_eval.py": [('ap.add_argument("--test-root", default="/mnt/e/VLA-DATASET/rlbench/peract/test")',
                              'ap.add_argument("--test-root", default=os.path.join(paths.RLBENCH_PERACT, "test"))')],
    "calvin/compose_chains.py": [
        ('ap.add_argument("--labels", default="/mnt/d/VLA-/data/calvin/labels")', 'ap.add_argument("--labels", default=paths.CALVIN_LABELS)'),
        ('ap.add_argument("--out", default="/mnt/d/VLA-/data/calvin/planner")', 'ap.add_argument("--out", default=paths.CALVIN_PLANNER)'),
        ('yaml.safe_load(open("/mnt/d/VLA-/third_party/calvin/calvin_models/conf/annotations/new_playtable.yaml"))',
         'yaml.safe_load(open(paths.CALVIN_TRAIN_ANN))'),
    ],
    "calvin/sim.py": [('CALVIN_ROOT = Path(os.environ.get("CALVIN_ROOT", "/mnt/d/VLA-/third_party/calvin"))', 'CALVIN_ROOT = Path(paths.CALVIN_ROOT)')],
    "calvin/labels.py": [
        ('ap.add_argument("--shards", default="/mnt/e/VLA-DATASET/calvin")', 'ap.add_argument("--shards", default=paths.CALVIN_SHARDS)'),
        ('ap.add_argument("--meta", default="/mnt/d/VLA-/data/calvin/fetch_state/meta")', 'ap.add_argument("--meta", default=paths.CALVIN_META)'),
        ('ap.add_argument("--out", default="/mnt/d/VLA-/data/calvin/labels")', 'ap.add_argument("--out", default=paths.CALVIN_LABELS)'),
    ],
    "calvin/test_symbolic.py": [('ap.add_argument("--meta", default="/mnt/d/VLA-/data/calvin/fetch_state/meta/task_D_D/validation")',
                                 'ap.add_argument("--meta", default=os.path.join(paths.CALVIN_META, "task_D_D", "validation"))')],
    "calvin/export_eval_chains.py": [('open("/mnt/d/VLA-/data/calvin/official_eval_chains.json", "w")', 'open(paths.CALVIN_EVAL_CHAINS, "w")')],
    "alfred/render.py": [
        ('ALFRED_ROOT = os.environ.get("ALFRED_ROOT", "/mnt/d/VLA-/third_party/alfred")', 'ALFRED_ROOT = paths.ALFRED_ROOT'),
        ('ap.add_argument("--data", default="/mnt/e/VLA-DATASET/alfred/json_2.1.0")', 'ap.add_argument("--data", default=paths.ALFRED_JSON)'),
        ('ap.add_argument("--out", default="/mnt/e/VLA-DATASET/alfred/renders")', 'ap.add_argument("--out", default=paths.ALFRED_RENDERS)'),
    ],
    "tests/test_rlbench_geometry.py": [('gzip.open("/mnt/d/VLA-/data/rlbench/keyframe_dataset/test/stack_blocks.pkl.gz")',
                                        'gzip.open(os.path.join(paths.RLBENCH_KEYFRAMES, "test", "stack_blocks.pkl.gz"))')],
    "rlbench/build_dataset.py": [
        ("(PerAct split on the SSD, e.g. E:/VLA-DATASET/rlbench/peract/train/<task>/all_variations/...)",
         "(PerAct split under hvla.paths.RLBENCH_PERACT, e.g. <...>/train/<task>/all_variations/...)"),
        ('ap.add_argument("--src", default="/mnt/e/VLA-DATASET/rlbench/peract")', 'ap.add_argument("--src", default=paths.RLBENCH_PERACT)'),
        ('ap.add_argument("--out", default="/mnt/d/VLA-/data/rlbench/keyframe_dataset")', 'ap.add_argument("--out", default=paths.RLBENCH_KEYFRAMES)'),
    ],
    "train/train_rt1.py": [
        ('def __init__(self, path="D:/VLA-/data/calvin/use_embeddings.npz"):', 'def __init__(self, path=paths.CALVIN_USE):'),
        ('ap.add_argument("--shards", default="D:/VLA-/data/calvin/shards")', 'ap.add_argument("--shards", default=paths.CALVIN_SHARDS)'),
        ('ap.add_argument("--labels", default="D:/VLA-/data/calvin/labels")', 'ap.add_argument("--labels", default=paths.CALVIN_LABELS)'),
        ('ap.add_argument("--meta", default="D:/VLA-/data/calvin/fetch_state/meta")', 'ap.add_argument("--meta", default=paths.CALVIN_META)'),
        ('ap.add_argument("--compound-dir", default="D:/VLA-/data/calvin/planner")', 'ap.add_argument("--compound-dir", default=paths.CALVIN_PLANNER)'),
    ],
    "train/train_planner.py": [('ap.add_argument("--planner-dir", default="D:/VLA-/data/calvin/planner")', 'ap.add_argument("--planner-dir", default=paths.CALVIN_PLANNER)')],
    "train/train_executor.py": [
        ('ap.add_argument("--shards", default="D:/VLA-/data/calvin/shards", help="root with <split>/<part>/shard_*.npz")',
         'ap.add_argument("--shards", default=paths.CALVIN_SHARDS, help="root with <split>/<part>/shard_*.npz")'),
        ('ap.add_argument("--labels", default="D:/VLA-/data/calvin/labels")', 'ap.add_argument("--labels", default=paths.CALVIN_LABELS)'),
        ('ap.add_argument("--meta", default="D:/VLA-/data/calvin/fetch_state/meta")', 'ap.add_argument("--meta", default=paths.CALVIN_META)'),
        ('ap.add_argument("--compound-dir", default="D:/VLA-/data/calvin/planner")', 'ap.add_argument("--compound-dir", default=paths.CALVIN_PLANNER)'),
    ],
    "rlbench/planner_data.py": [('ROOT = os.environ.get("HVLA_ROOT", "D:/VLA-")', 'ROOT = paths.PROJECT')],
}

for rel, edits in EDITS.items():
    fn = R + rel
    s = open(fn, encoding="utf-8").read()
    for old, new in edits:
        n = s.count(old)
        assert n == 1, f"{rel}: expected 1 match, found {n}: {old[:70]}"
        s = s.replace(old, new)
    if "from hvla import paths" not in s:
        # insert after the module docstring and the stdlib/third-party import block: before the first hvla import,
        # or else after the last top-level import line
        m = re.search(r"^from hvla\.", s, flags=re.M)
        if m:
            s = s[:m.start()] + "from hvla import paths\n" + s[m.start():]
        else:
            last = list(re.finditer(r"^(import |from )\S+.*$", s, flags=re.M))[-1]
            s = s[:last.end()] + "\n\nfrom hvla import paths" + s[last.end():]
    if "os.path" in s and not re.search(r"^import os$", s, flags=re.M):
        s = s.replace("from hvla import paths", "import os\n\nfrom hvla import paths", 1)
    open(fn, "w", encoding="utf-8", newline="\n").write(s)
    print("refactored", rel)
