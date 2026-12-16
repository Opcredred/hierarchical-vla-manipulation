import asyncio
import json
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        res = await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {"includeOutputs": True}})
        cells = res.data["result"]["cells"]
        for i, cell in enumerate(cells):
            meta = {k: v for k, v in cell.items() if k not in ("source", "outputs")}
            src_first = "".join(cell.get("source", []))[:40].replace("\n", " ")
            print(f"Cell {i} ({cell.get('id')}) [{src_first}]: meta={meta}")
            for o in cell.get("outputs", []):
                print(f"    output type={o.get('output_type')}")
                if "text" in o:
                    print(f"      text: {repr(''.join(o['text'])[:100])}")
                if "ename" in o:
                    print(f"      error: {o.get('ename')}: {o.get('evalue')}")

if __name__ == "__main__":
    asyncio.run(main())
