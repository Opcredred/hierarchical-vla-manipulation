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
        for c_idx, cell in enumerate(cells):
            src_first = "".join(cell.get("source", []))[:60].replace("\n", " ")
            outputs = cell.get("outputs", [])
            print(f"Cell {c_idx} (id={cell.get('id')}) [{src_first}]: {len(outputs)} outputs")
            for out in outputs:
                if out.get("output_type") == "error":
                    print(f"  [ERROR] {out.get('ename')}: {out.get('evalue')}")
                elif "text" in out:
                    text_str = "".join(out["text"])
                    lines = text_str.strip().splitlines()
                    for l in lines[:5]:
                        print(f"  [TEXT] {l}")
                    if len(lines) > 5:
                        print(f"  ... ({len(lines)} total lines)")

if __name__ == "__main__":
    asyncio.run(main())
