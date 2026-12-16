import os
import glob
import json
from pathlib import Path

# 1. Check CALVIN P2_rt1_s0
p2_dir = Path('G:/My Drive/VLA-project/results/calvin/ABC/P2_rt1_s0')
print("--- CALVIN ABC P2_rt1_s0 ---")
if p2_dir.exists():
    files = list(p2_dir.glob('chains.w*of4.jsonl'))
    total_chains = 0
    worker_counts = {}
    for f in sorted(files):
        lines = [line.strip() for line in f.read_text(encoding='utf-8', errors='ignore').splitlines() if line.strip()]
        worker_counts[f.name] = len(lines)
        total_chains += len(lines)
    print(f"Total chains completed: {total_chains} / 1000")
    print(f"Workers: {worker_counts}")
    sum_file = p2_dir / 'summary.json'
    if sum_file.exists():
        print("summary.json EXISTS!")
else:
    print("Directory not found!")

# 2. Check CALVIN P1_hierarchical_s0
p1_dir = Path('G:/My Drive/VLA-project/results/calvin/ABC/P1_hierarchical_s0')
print("\n--- CALVIN ABC P1_hierarchical_s0 ---")
if p1_dir.exists():
    files = list(p1_dir.glob('chains.w*of4.jsonl'))
    total_chains = 0
    worker_counts = {}
    for f in sorted(files):
        lines = [line.strip() for line in f.read_text(encoding='utf-8', errors='ignore').splitlines() if line.strip()]
        worker_counts[f.name] = len(lines)
        total_chains += len(lines)
    print(f"Total chains completed: {total_chains} / 1000")
    print(f"Workers: {worker_counts}")
    sum_file = p1_dir / 'summary.json'
    if sum_file.exists():
        print("summary.json EXISTS!")
else:
    print("Directory not found!")

# 3. Check ALFRED render_train
print("\n--- ALFRED render_alfred_train ---")
alfred_logs = list(Path('G:/My Drive/VLA-project/runs/alfred/render_logs').glob('*.log')) if Path('G:/My Drive/VLA-project/runs/alfred/render_logs').exists() else []
print(f"Render log files: {[f.name for f in alfred_logs]}")
for log in alfred_logs:
    lines = log.read_text(encoding='utf-8', errors='ignore').strip().splitlines()
    last_lines = lines[-3:] if len(lines) >= 3 else lines
    print(f"[{log.name}] ({len(lines)} lines):")
    for l in last_lines:
        print("  ", l)

# Check rendered episodes in archive/alfred
render_dir = Path('G:/My Drive/VLA-project/archive/alfred/renders/train')
if render_dir.exists():
    # count subdirectories
    subdirs = [p for p in render_dir.iterdir() if p.is_dir()]
    print(f"Rendered directories in {render_dir}: {len(subdirs)}")
else:
    print(f"Render dir {render_dir} does not exist yet (or is local SSD on colab).")
