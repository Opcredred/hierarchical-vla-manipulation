import asyncio
import json
import time
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cells = (await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {}})).data["result"]["cells"]
        status_cell = [c for c in cells if "".join(c.get("source", [])).startswith("# [cell:status]")][0]
        cid = status_cell["id"]
        print(f"Triggering run_code_cell on {cid}...")
        res = await c.call_tool("colab_call", {"tool": "run_code_cell", "arguments": {"cellId": cid}})
        print("run_code_cell returned. Now polling get_cells with includeOutputs=True...")
        for i in range(5):
            await asyncio.sleep(2)
            cres = await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {"includeOutputs": True}})
            matching = [cell for cell in cres.data["result"]["cells"] if cell["id"] == cid][0]
            outs = matching.get("outputs", [])
            print(f"Poll {i+1}: {len(outs)} outputs")
            if outs:
                for o in outs:
                    print(o)
                break

if __name__ == "__main__":
    asyncio.run(main())
