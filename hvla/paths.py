"""Central path configuration: every file/directory location used by hvla comes from here (decision D12).

Platform is auto-detected; any root can be overridden with an environment variable.

  root        laptop (Windows)          laptop (WSL)              Google Colab
  PROJECT     D:/VLA-                   /mnt/d/VLA-               /content/drive/MyDrive/VLA-project   (HVLA_PROJECT)
  ARCHIVE     E:/VLA-DATASET            /mnt/e/VLA-DATASET        <PROJECT>/archive                    (HVLA_ARCHIVE)
  FAST        = PROJECT                 = PROJECT                 /content/fast (local SSD, per session) (HVLA_FAST)
  THIRD_PARTY <PROJECT>/third_party     <PROJECT>/third_party     /content/third_party                 (HVLA_THIRD_PARTY)

PROJECT holds small/medium persistent data, runs and results. ARCHIVE holds big raw datasets (dataset SSD on the
laptop; Google Drive on Colab). FAST holds hot copies that training reads with random access (on Colab the Drive
mount is too slow for that, so the setup notebook copies shards there at session start).
Python 3.8 compatible.
"""
import os
import sys


def _platform():
    if "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules or os.path.exists("/content/drive"):
        return "colab"
    if os.name == "nt":
        return "windows"
    return "wsl"


PLATFORM = _platform()
_DEFAULTS = {
    "windows": ("D:/VLA-", "E:/VLA-DATASET", None, None),
    "wsl": ("/mnt/d/VLA-", "/mnt/e/VLA-DATASET", None, None),
    "colab": ("/content/drive/MyDrive/VLA-project", None, "/content/fast", "/content/third_party"),
}[PLATFORM]

PROJECT = os.environ.get("HVLA_PROJECT", _DEFAULTS[0])
ARCHIVE = os.environ.get("HVLA_ARCHIVE", _DEFAULTS[1] or os.path.join(PROJECT, "archive"))
FAST = os.environ.get("HVLA_FAST", _DEFAULTS[2] or PROJECT)
THIRD_PARTY = os.environ.get("HVLA_THIRD_PARTY", _DEFAULTS[3] or os.path.join(PROJECT, "third_party"))
DATA = os.path.join(PROJECT, "data")
RUNS = os.path.join(PROJECT, "runs")
RESULTS = os.path.join(PROJECT, "results")
HF_HOME = os.environ.get("HF_HOME", os.path.join(PROJECT, ".hf_cache"))

# ---- CALVIN
CALVIN_ROOT = os.environ.get("CALVIN_ROOT", os.path.join(THIRD_PARTY, "calvin"))
CALVIN_ARCHIVE = os.path.join(ARCHIVE, "calvin")                       # fetched shards (archive) + full zips
CALVIN_SHARDS = os.environ.get("HVLA_CALVIN_SHARDS", os.path.join(FAST, "data", "calvin", "shards"))  # hot copy
CALVIN_META = os.path.join(DATA, "calvin", "fetch_state", "meta")      # annotations, hydra configs, statistics
CALVIN_FETCH_STATE = os.path.join(DATA, "calvin", "fetch_state")
CALVIN_LABELS = os.path.join(DATA, "calvin", "labels")
CALVIN_PLANNER = os.path.join(DATA, "calvin", "planner")
CALVIN_USE = os.path.join(DATA, "calvin", "use_embeddings.npz")
CALVIN_EVAL_CHAINS = os.path.join(DATA, "calvin", "official_eval_chains.json")
CALVIN_TRAIN_ANN = os.path.join(CALVIN_ROOT, "calvin_models", "conf", "annotations", "new_playtable.yaml")

# ---- RLBench
# PerAct-18 episodes <split>/<task>/... : laptop = extracted on the SSD; Colab = unpacked per session on the local SSD
# from the zips kept on Drive (colab/stage_peract.sh), since ~4-5 M small files cannot live on Drive
RLBENCH_PERACT = os.environ.get("HVLA_RLBENCH_PERACT", os.path.join(FAST if PLATFORM == "colab" else ARCHIVE, "rlbench", "peract"))
RLBENCH_PERACT_ZIPS = os.path.join(ARCHIVE, "rlbench", "peract_zips")  # Colab: <split>/<task>.zip
RLBENCH_KEYFRAMES = os.path.join(DATA, "rlbench", "keyframe_dataset")
RLBENCH_STORE = os.environ.get("HVLA_RLBENCH_STORE", os.path.join(FAST, "data", "rlbench", "store"))
RLBENCH_PLANNER = os.path.join(DATA, "rlbench", "planner")
RLBENCH_FETCH_STATE = os.path.join(DATA, "rlbench", "fetch_state")

# ---- ALFRED
ALFRED_ROOT = os.environ.get("ALFRED_ROOT", os.path.join(THIRD_PARTY, "alfred"))
ALFRED_JSON = os.path.join(ARCHIVE, "alfred", "json_2.1.0")
ALFRED_RENDERS = os.path.join(ARCHIVE, "alfred", "renders")


def p(*parts):
    """Path under PROJECT (e.g. p('runs', 'calvin', 'executor_D_s0'))."""
    return os.path.join(PROJECT, *parts)
