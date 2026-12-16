import sys
import asyncio
import warnings
warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def run_colab(mode: str = "val"):
    if mode == "val":
        code_str = """import subprocess
print("=== EXECUTOR VAL LINES ===")
print(subprocess.getoutput("grep 'VAL' /content/drive/MyDrive/VLA-project/runs/orchestrator/logs/train_alfred_executor_s0.log"))
print("\\n=== FLAT G VAL LINES ===")
print(subprocess.getoutput("grep 'VAL' /content/drive/MyDrive/VLA-project/runs/orchestrator/logs/train_alfred_flat_g_s0.log"))
"""
    elif mode == "tail":
        code_str = """import subprocess
print("=== EXECUTOR LATEST ===")
print(subprocess.getoutput("tail -n 5 /content/drive/MyDrive/VLA-project/runs/orchestrator/logs/train_alfred_executor_s0.log"))
print("\\n=== FLAT G LATEST ===")
print(subprocess.getoutput("tail -n 5 /content/drive/MyDrive/VLA-project/runs/orchestrator/logs/train_alfred_flat_g_s0.log"))
print("\\n=== GPU STATUS ===")
print(subprocess.getoutput("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"))
"""
    elif mode == "state":
        code_str = """import json, os
p = "/content/drive/MyDrive/VLA-project/runs/orchestrator/state_gpu-cpu-prep-net.json"
if os.path.exists(p):
    s = json.load(open(p))
    print("RUNNING:", json.dumps(s.get("running", {}), indent=2))
    done = [j["name"] for j in s.get("jobs", []) if j.get("status") == "done"]
    pending = [j["name"] for j in s.get("jobs", []) if j.get("status") == "pending"]
    failed = [j["name"] for j in s.get("jobs", []) if j.get("status") == "failed"]
    print(f"DONE ({len(done)}):", done[-5:] if done else [])
    print(f"PENDING ({len(pending)}):", pending)
    if failed:
        print(f"FAILED ({len(failed)}):", failed)
else:
    print("state file not found")
"""
    elif mode.startswith("sh:"):
        cmd = mode[3:]
        code_str = f"""import subprocess
print(subprocess.getoutput({repr(cmd)}))
"""
    else:
        code_str = mode

    async with Client(URL, timeout=130) as c:
        cid = "Sn0tBbgHA23C"
        await c.call_tool("colab_call", {"tool": "update_cell", "arguments": {"cellId": cid, "content": code_str}})
        await c.call_tool("colab_call", {"tool": "run_code_cell", "arguments": {"cellId": cid}})
        for _ in range(15):
            await asyncio.sleep(1)
            cres = await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {"includeOutputs": True}})
            cells = cres.data["result"]["cells"]
            matching = [cell for cell in cells if cell.get("id") == cid]
            if matching and matching[0].get("outputs"):
                for o in matching[0]["outputs"]:
                    if "text" in o:
                        print("".join(o["text"]).strip())
                break

if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "val"
    asyncio.run(run_colab(m))
