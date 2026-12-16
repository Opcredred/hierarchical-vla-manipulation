import asyncio
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cid = "Sn0tBbgHA23C"
        code = """import os, subprocess, glob

print("=== HOST & HARDWARE STATUS ===")
print("Host:", os.uname().nodename)
print(subprocess.getoutput("uptime"))
print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader"))
print(subprocess.getoutput("df -h /content /content/drive/MyDrive"))

print("\\n=== ALFRED RENDER STATUS ===")
render_cnt = int(subprocess.getoutput("ls /content/drive/MyDrive/VLA-project/archive/alfred/renders/train/*.npz 2>/dev/null | wc -l") or 0)
print(f"Rendered npz count: {render_cnt} / 6574 ({render_cnt/6574*100:.2f}%)")

print("\\n=== ACTIVE WORKERS (thor / alfred / python) ===")
print(subprocess.getoutput("ps aux | grep -E 'alfred|thor|orchestrate' | grep -v grep"))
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
