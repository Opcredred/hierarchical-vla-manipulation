import json
from pathlib import Path

calvin_root = Path('G:/My Drive/VLA-project/results/calvin/ABC')
print("==========================================================================")
print("                   CALVIN SPLIT ABC BENCHMARK MATRIX                      ")
print("==========================================================================")

runs = [
    # Protocol P2 (Multi-Step Compound Instructions)
    ("P2 Hierarchical (Ours)", "P2_hierarchical_s0"),
    ("P2 Flat Baseline", "P2_flat_s0"),
    ("P2 RT-1 Baseline", "P2_rt1_s0"),
    # Protocol P1 (Sequential Rollouts / Official Subtasks)
    ("P1 Hierarchical (Ours)", "P1_hierarchical_s0"),
    ("P1 Flat Baseline", "P1_flat_s0"),
    ("P1 RT-1 Baseline", "P1_rt1_s0"),
    ("P1 Executor Raw", "P1_executor_raw_s0"),
    # Planner Only
    ("Planner-Only Baseline", "planner_only_s0")
]

for title, subdir in runs:
    p = calvin_root / subdir
    sum_file = p / 'summary.json'
    po_file = p / 'planner_only.json'
    
    if po_file.exists():
        po_data = json.loads(po_file.read_text(encoding='utf-8'))
        print(f"\n--- {title} [{subdir}] ---")
        for k, v in po_data.items():
            print(f"  {k}: {v}")
        continue
        
    if not sum_file.exists():
        print(f"\n--- {title} [{subdir}] ---: summary.json NOT FOUND")
        continue
        
    data = json.loads(sum_file.read_text(encoding='utf-8'))
    print(f"\n--- {title} [{subdir}] ---")
    print(f"  Agent: {data.get('agent')}, Protocol: {data.get('protocol')}, Chains: {data.get('n_chains')}, Complete: {data.get('complete')}")
    print(f"  Avg completed chain length: {data.get('avg_len', data.get('mean_subgoals', 'N/A'))}")
    
    # Check chain lengths / success distribution if present
    chain_lens = data.get('chain_lengths') or data.get('subgoal_success_rate') or {}
    if chain_lens:
        print(f"  Chain length distribution / Subgoal success: {chain_lens}")
    
    # Also check if raw chains.w*of4.jsonl can provide exact multi-step breakdown
    files = list(p.glob('chains.w*of4.jsonl'))
    if files:
        chains = []
        for f in files:
            for l in open(f, encoding='utf-8', errors='ignore'):
                if l.strip():
                    chains.append(json.loads(l))
        if chains:
            n = len(chains)
            succs = [c.get('success', 0) for c in chains]
            mean_s = sum(succs) / n
            ge1 = sum(1 for s in succs if s >= 1) / n * 100
            ge2 = sum(1 for s in succs if s >= 2) / n * 100
            ge3 = sum(1 for s in succs if s >= 3) / n * 100
            ge4 = sum(1 for s in succs if s >= 4) / n * 100
            ge5 = sum(1 for s in succs if s >= 5) / n * 100
            print(f"  Detailed Chains ({n} total):")
            print(f"    Mean subgoals: {mean_s:.4f}")
            print(f"    >= 1 subgoals: {ge1:.2f}% | >= 2: {ge2:.2f}% | >= 3: {ge3:.2f}% | >= 4: {ge4:.2f}% | 5/5: {ge5:.2f}%")
