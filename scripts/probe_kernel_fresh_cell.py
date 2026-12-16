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
        print(f"Executing cell {cid}...")
        run_res = await c.call_tool("colab_call", {"tool": "run_code_cell", "arguments": {"cellId": cid}})
        print("run_code_cell response:", run_res.data)
        
        for i in range(12):
            await asyncio.sleep(2)
            cres = await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {"includeOutputs": True}})
            cells = cres.data["result"]["cells"]
            matching = [cell for cell in cells if cell.get("id") == cid]
            if matching:
                outs = matching[0].get("outputs", [])
                cnt = matching[0].get("execution_count")
                print(f"Poll {i+1}: execution_count={cnt}, outputs={len(outs)}")
                if outs:
                    for o in outs:
                        if "text" in o:
                            print("OUTPUT:\n", "".join(o["text"]))
                        else:
                            print("OUTPUT:", o)
                    break

if __name__ == "__main__":
    asyncio.run(main())
