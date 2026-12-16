import asyncio
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cid = "Sn0tBbgHA23C"
        code = """import os, subprocess, time

print("=== KILLING HUNG ALFRED PROCESSES ===")
# Kill Thor and Alfred render workers, but KEEP orchestrator intact
subprocess.run("pkill -9 -f 'thor-201909061227'", shell=True)
subprocess.run("pkill -9 -f 'hvla.alfred.render'", shell=True)
subprocess.run("pkill -9 -f 'alfred_render.sh'", shell=True)

print("Killed hung processes. Waiting 15s for orchestrator watchdog to register exit...")
time.sleep(15)

print("\\n=== ORCHESTRATOR STATUS ===")
print(subprocess.getoutput("ps aux | grep orchestrate | grep -v grep"))

print("\\n=== ORCHESTRATOR LOG (LAST 20 LINES) ===")
print(subprocess.getoutput("tail -n 20 /content/drive/MyDrive/VLA-project/runs/orchestrator/orchestrator.log"))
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
