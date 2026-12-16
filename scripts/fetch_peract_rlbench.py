"""Download PerAct's pre-generated RLBench-18 data (HF dataset hqfang/rlbench-18-tasks) to the dataset SSD
(approved A5). Per task zip: download (resumable, checksummed by huggingface_hub), extract, verify the
episode count, delete the zip (caps peak disk use). Waits for the SSD if it disconnects.

Splits: train (100 demos/task) + test (the fixed PerAct test episodes, 25/task). val is optional (--val).
Layout: E:/VLA-DATASET/rlbench/peract/<split>/<task>/all_variations/episodes/episode<i>/...
Run (Windows venv): .venv\\Scripts\\python scripts\\fetch_peract_rlbench.py [--val] [--wait-for-calvin]
"""
import argparse
import os
import sys

if os.name == "nt":
    # the Rust 'xet' backend crashed with Windows error 1450 under load; elsewhere it is ~8x faster than the classic
    # LFS path (Colab: 76 vs ~9 MB/s, RESEARCH_LOG Entry 28)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ["HF_HUB_OFFLINE"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hvla import paths  # noqa: E402
import shutil
import time
import zipfile

from huggingface_hub import HfApi, hf_hub_download

REPO = "hqfang/rlbench-18-tasks"
ROOT = paths.RLBENCH_PERACT
STATE = paths.RLBENCH_FETCH_STATE


DRIVE_ROOT = paths.ARCHIVE   # dataset archive root (laptop: the USB SSD, may disconnect; Colab: Google Drive)


def wait_drive():
    t0 = time.time()
    while not os.path.isdir(DRIVE_ROOT):
        if time.time() - t0 > 24 * 3600:
            sys.exit("SSD missing for >24 h")
        print("SSD missing, waiting ...", flush=True)
        time.sleep(60)
    os.makedirs(ROOT, exist_ok=True)


def keep_zip(f, split, task, done_flag):
    """Colab: download to the local SSD, CRC-check, count episodes from the zip index, copy the zip to Drive."""
    t0 = time.time()
    local = os.path.join(paths.FAST, "_peract_zips")
    zp = hf_hub_download(REPO, f, repo_type="dataset", local_dir=local)
    dl = time.time() - t0
    with zipfile.ZipFile(zp) as z:
        bad = z.testzip()
        if bad:
            raise IOError(f"corrupt member {bad} in {f}")
        eps = {n.split("/")[3] for n in z.namelist()
               if n.startswith(f"{task}/all_variations/episodes/episode") and n.count("/") >= 4}
    dst = os.path.join(paths.RLBENCH_PERACT_ZIPS, split)
    os.makedirs(dst, exist_ok=True)
    tmp = os.path.join(dst, f"{task}.zip.part")
    shutil.copyfile(zp, tmp)
    os.replace(tmp, os.path.join(dst, f"{task}.zip"))
    size = os.path.getsize(zp)
    os.remove(zp)
    open(done_flag, "w").write(f"{len(eps)} episodes (zip kept on Drive)\n")
    print(f"{split}/{task}: {size / 1e9:.1f} GB in {dl / 60:.1f} min, {len(eps)} episodes, zip -> Drive", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--wait-for-calvin", action="store_true")
    a = ap.parse_args()
    if a.wait_for_calvin:
        # the driver log may be UTF-8 or UTF-16 (PowerShell redirection): check the raw bytes for both
        marker = "=== ALL DONE"
        while True:
            raw = open("D:/VLA-/data/calvin/fetch_state/fetch_all_driver.log", "rb").read()
            if marker.encode("utf-8") in raw or marker.encode("utf-16-le") in raw:
                break
            time.sleep(60)
    os.makedirs(STATE, exist_ok=True)
    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".zip")]
    splits = ["train", "test"] + (["val"] if a.val else [])
    files = [f for f in files if f.split("/")[1] in splits]
    print(f"{len(files)} zips to process", flush=True)
    for f in sorted(files, key=lambda x: (x.split("/")[1] != "test", x)):   # test split first (smaller)
        split, task = f.split("/")[1], os.path.basename(f)[:-4]
        done_flag = os.path.join(STATE, f"{split}_{task}.done")
        if os.path.exists(done_flag):
            continue
        wait_drive()
        if paths.PLATFORM == "colab":
            keep_zip(f, split, task, done_flag)
            continue
        dst = os.path.join(ROOT, split)
        os.makedirs(dst, exist_ok=True)
        t0 = time.time()
        zp = hf_hub_download(REPO, f, repo_type="dataset", local_dir=os.path.join(ROOT, "_zips"))
        dl = time.time() - t0
        with zipfile.ZipFile(zp) as z:
            bad = z.testzip()   # CRC check of every member before extracting
            if bad:
                raise IOError(f"corrupt member {bad} in {f}")
            z.extractall(dst)
        eps = os.path.join(dst, task, "all_variations", "episodes")
        n = len(os.listdir(eps)) if os.path.isdir(eps) else -1
        size = os.path.getsize(zp)
        os.remove(zp)
        open(done_flag, "w").write(f"{n} episodes\n")
        print(f"{split}/{task}: {size / 1e9:.1f} GB in {dl / 60:.1f} min, {n} episodes", flush=True)
    shutil.rmtree(os.path.join(ROOT, "_zips"), ignore_errors=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
