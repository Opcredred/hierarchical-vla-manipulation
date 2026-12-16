import json
from pathlib import Path

for d in ['results/calvin/ABC/P2_rt1_s0', 'results/calvin/ABC/P1_hierarchical_s0']:
    p = Path('G:/My Drive/VLA-project') / d
    print(f"\n=================== {d} ===================")
    for cf in sorted(p.glob('chains.w*of4.jsonl')):
        lines = [line for line in cf.read_text(encoding='utf-8', errors='ignore').splitlines() if line.strip()]
        last_rec = json.loads(lines[-1]) if lines else {}
        print(f"[{cf.name}] ({len(lines)} chains, size={cf.stat().st_size}): last chain_idx={last_rec.get('chain_idx')}, success_subgoals={last_rec.get('success_subgoals')}/{last_rec.get('total_subgoals')}")
