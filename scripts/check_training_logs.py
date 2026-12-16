import sys
sys.stdout.reconfigure(encoding="utf-8")
import asyncio
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cid = "Sn0tBbgHA23C"
        code = """import os, subprocess

print("=== EXECUTOR TRAINING LOG ===")
log = '/content/drive/MyDrive/VLA-project/runs/orchestrator/logs/train_alfred_executor_s0.log'
if os.path.exists(log):
    print(subprocess.getoutput(f"tail -n 25 '{log}'"))
else:
    print("Log not found")

print("\\n=== FLAT G TRAINING LOG ===")
log_flat = '/content/drive/MyDrive/VLA-project/runs/orchestrator/logs/train_alfred_flat_g_s0.log'
if os.path.exists(log_flat):
    print(subprocess.getoutput(f"tail -n 25 '{log_flat}'"))
else:
    print("Log not found")

print("\\n=== RUNNING PROCESSES ===")
print(subprocess.getoutput("ps aux | grep -E 'python.*(train_alfred|orchestrator)' | grep -v grep"))

print("\\n=== GPU USAGE ===")
print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader"))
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
