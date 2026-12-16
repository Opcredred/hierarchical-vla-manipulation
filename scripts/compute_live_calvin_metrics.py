import asyncio
import json
import time
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cid = "Sn0tBbgHA23C"
        code = """import glob, json, os

for name, p in [('CALVIN ABC P2 RT-1 baseline', '/content/drive/MyDrive/VLA-project/results/calvin/ABC/P2_rt1_s0'),
                ('CALVIN ABC P1 Hierarchical (Ours)', '/content/drive/MyDrive/VLA-project/results/calvin/ABC/P1_hierarchical_s0')]:
    files = sorted(glob.glob(os.path.join(p, 'chains.w*of4.jsonl')))
    chains = []
    for f in files:
        for l in open(f):
            if l.strip():
                chains.append(json.loads(l))
    n = len(chains)
    if not n:
        print(f"=== {name}: 0 chains ===")
        continue
    successes = [c.get('success', 0) for c in chains]
    mean_sg = sum(successes) / n
    ge1 = sum(1 for s in successes if s >= 1) / n * 100
    ge2 = sum(1 for s in successes if s >= 2) / n * 100
    ge3 = sum(1 for s in successes if s >= 3) / n * 100
    ge4 = sum(1 for s in successes if s >= 4) / n * 100
    ge5 = sum(1 for s in successes if s >= 5) / n * 100
    print(f"=== {name} ({n} chains) ===")
    print(f"  Mean completed subgoals: {mean_sg:.4f}")
    print(f"  >= 1 subgoals: {ge1:.2f}%")
    print(f"  >= 2 subgoals: {ge2:.2f}%")
    print(f"  >= 3 subgoals: {ge3:.2f}%")
    print(f"  >= 4 subgoals: {ge4:.2f}%")
    print(f"  Full 5 subgoals: {ge5:.2f}%")
"""
        await c.call_tool("colab_call", {"tool": "update_cell", "arguments": {"cellId": cid, "content": code}})
        await c.call_tool("colab_call", {"tool": "run_code_cell", "arguments": {"cellId": cid}})
        
        for i in range(15):
            await asyncio.sleep(2)
            cres = await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {"includeOutputs": True}})
            cells = cres.data["result"]["cells"]
            matching = [cell for cell in cells if cell.get("id") == cid]
            if matching:
                outs = matching[0].get("outputs", [])
                if outs:
                    for o in outs:
                        if "text" in o:
                            print("".join(o["text"]))
                    break

if __name__ == "__main__":
    asyncio.run(main())
