import asyncio
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cid = "Sn0tBbgHA23C"
        code = """import glob, json, os

print("=== CALVIN ABC SUMMARIES ===")
for p in sorted(glob.glob('/content/drive/MyDrive/VLA-project/results/calvin/ABC/*/summary.json')):
    d = json.load(open(p))
    name = os.path.basename(os.path.dirname(p))
    print(f"[{name}] agent={d.get('agent')} proto={d.get('protocol')} n_chains={d.get('n_chains')} avg_len={d.get('avg_len')}")
    print("  subgoal_success_rate:", d.get('subgoal_success_rate'))
    print("  chain_lengths:", d.get('chain_lengths'))

for p in sorted(glob.glob('/content/drive/MyDrive/VLA-project/results/calvin/ABC/*/planner_only.json')):
    d = json.load(open(p))
    name = os.path.basename(os.path.dirname(p))
    print(f"[{name}]:", d)
"""
        await c.call_tool("colab_call", {"tool": "update_cell", "arguments": {"cellId": cid, "content": code}})
        await c.call_tool("colab_call", {"tool": "run_code_cell", "arguments": {"cellId": cid}})
        await asyncio.sleep(2)
        cres = await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {"includeOutputs": True}})
        cells = cres.data["result"]["cells"]
        matching = [cell for cell in cells if cell.get("id") == cid]
        if matching and matching[0].get("outputs"):
            for o in matching[0]["outputs"]:
                if "text" in o:
                    print("".join(o["text"]).strip())

if __name__ == "__main__":
    asyncio.run(main())
