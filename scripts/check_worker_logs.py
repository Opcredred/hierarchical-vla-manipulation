from pathlib import Path

for d in ['results/calvin/ABC/P2_rt1_s0', 'results/calvin/ABC/P1_hierarchical_s0']:
    p = Path('G:/My Drive/VLA-project') / d
    print(f"\n=================== {d} ===================")
    if not p.exists():
        print("Directory does not exist!")
        continue
    for wf in sorted(p.glob('worker*.log')):
        lines = [line for line in wf.read_text(encoding='utf-8', errors='ignore').splitlines() if line.strip()]
        last_lines = lines[-5:] if len(lines) >= 5 else lines
        print(f"--- {wf.name} (total lines: {len(lines)}, size: {wf.stat().st_size} bytes, modified: {wf.stat().st_mtime}) ---")
        for l in last_lines:
            print("  ", l)
