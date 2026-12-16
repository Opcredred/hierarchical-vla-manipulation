import asyncio
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cid = "Sn0tBbgHA23C"
        code = """import os, subprocess

print("=== ACTIVE PROCESSES ===")
print(subprocess.getoutput("ps aux | grep -E 'alfred|thor' | grep -v grep"))

print("\\n=== ALFRED RENDER COUNT ===")
cnt = int(subprocess.getoutput("ls /content/drive/MyDrive/VLA-project/archive/alfred/renders/train/*.npz 2>/dev/null | wc -l") or 0)
print(f"Total rendered: {cnt} / 6574 ({cnt/6574*100:.2f}%)")

print("\\n=== WORKER LOGS ===")
for w in [0, 1, 2]:
    log = f"/content/drive/MyDrive/VLA-project/runs/alfred/render_logs/train_w{w}.log"
    print(f"--- train_w{w}.log ---")
    if os.path.exists(log):
        print(subprocess.getoutput(f"tail -n 8 '{log}'"))
    else:
        print("Not found")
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
