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
        code = """import glob, os, subprocess

print("=== LOCAL / DRIVE CALVIN RECORD COUNT ===")
for p in ['results/calvin/ABC/P2_rt1_s0', 'results/calvin/ABC/P1_hierarchical_s0']:
    full = os.path.join('/content/drive/MyDrive/VLA-project', p)
    files = sorted(glob.glob(os.path.join(full, 'chains.w*of4.jsonl')))
    total = 0
    counts = {}
    for f in files:
        cnt = int(subprocess.getoutput(f'wc -l < "{f}"') or 0)
        counts[os.path.basename(f)] = cnt
        total += cnt
    print(f"{p}: total={total}, files={counts}")

print("\\n=== ALFRED WORKERS & RENDERS ===")
alfred_ps = subprocess.getoutput("ps aux | grep -E 'alfred|thor' | grep -v grep")
print(alfred_ps)
render_cnt = int(subprocess.getoutput("ls /content/drive/MyDrive/VLA-project/archive/alfred/renders/train/*.npz 2>/dev/null | wc -l") or 0)
print(f"ALFRED train rendered .npz count on Colab: {render_cnt}")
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
