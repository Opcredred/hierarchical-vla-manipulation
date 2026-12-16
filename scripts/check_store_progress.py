import asyncio
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cid = "Sn0tBbgHA23C"
        code = """import os, subprocess, glob

print("=== STORE PROCESS STATUS ===")
print(subprocess.getoutput("ps aux | grep -E 'alfred|store' | grep -v grep"))

store_dir = "/content/fast/data/alfred/store/train"
print(f"\\n=== FAST SSD STORE ({store_dir}) ===")
if os.path.exists(store_dir):
    print("Files in store:")
    for f in sorted(os.listdir(store_dir)):
        fp = os.path.join(store_dir, f)
        sz = os.path.getsize(fp) / (1024*1024)
        print(f"  {f:20s}: {sz:.2f} MB")
else:
    print("Store directory does not exist yet.")

print("\\n=== ORCHESTRATOR STATUS ===")
print(subprocess.getoutput("tail -n 10 /content/drive/MyDrive/VLA-project/runs/orchestrator/orchestrator.log"))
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
