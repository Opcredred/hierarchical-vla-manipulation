import asyncio
import json
import time
import uuid
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cells = (await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {}})).data["result"]["cells"]
        scratch = [cell for cell in cells if "".join(cell.get("source", [])).startswith("# [cell:scratch]")][0]
        cid = scratch["id"]
        
        token = f"MARKER_{uuid.uuid4().hex[:8]}"
        code = f"""# [cell:scratch]
import subprocess
print('{token}')
print('PYTHON KERNEL IS ALIVE!')
out = subprocess.getoutput('uptime; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader')
print(out)
"""
        print(f"Updating cell {cid} with token {token}...")
        await c.call_tool("colab_call", {"tool": "update_cell", "arguments": {"cellId": cid, "content": code}})
        
        print("Calling run_code_cell...")
        await c.call_tool("colab_call", {"tool": "run_code_cell", "arguments": {"cellId": cid}})
        
        print("Polling get_cells for token...")
        t0 = time.time()
        for i in range(15):
            await asyncio.sleep(2)
            cres = await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {"includeOutputs": True}})
            matching = [cell for cell in cres.data["result"]["cells"] if cell["id"] == cid][0]
            outs = matching.get("outputs", [])
            all_text = ""
            for o in outs:
                if "text" in o:
                    all_text += "".join(o["text"])
            if token in all_text:
                print(f"SUCCESS in {time.time() - t0:.1f}s! Output:")
                print(all_text)
                return
            else:
                print(f"Poll {i+1} ({time.time() - t0:.1f}s): {len(outs)} outputs, text={repr(all_text[:60])}")

        print("Timed out waiting for token!")

if __name__ == "__main__":
    asyncio.run(main())
