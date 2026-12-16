import asyncio
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cid = "Sn0tBbgHA23C"
        code = """import os, subprocess, glob

p1_cnt = subprocess.getoutput('cat /content/drive/MyDrive/VLA-project/results/calvin/ABC/P1_hierarchical_s0/chains.w*.jsonl 2>/dev/null | wc -l')
p2_cnt = subprocess.getoutput('cat /content/drive/MyDrive/VLA-project/results/calvin/ABC/P2_rt1_s0/chains.w*.jsonl 2>/dev/null | wc -l')
alf_cnt = subprocess.getoutput('ls /content/drive/MyDrive/VLA-project/archive/alfred/renders/train/*.npz 2>/dev/null | wc -l')

print(f"CALVIN P1 Hierarchical chains: {p1_cnt} / 1000")
print(f"CALVIN P2 RT-1 chains: {p2_cnt} / 1000")
print(f"ALFRED train rendered npz: {alf_cnt} / 6574")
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
