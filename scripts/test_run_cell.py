import asyncio
import json
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        cells = (await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {}})).data["result"]["cells"]
        status_cell = [c for c in cells if "".join(c.get("source", [])).startswith("# [cell:status]")][0]
        print(f"Status cell id: {status_cell['id']}")
        res = await c.call_tool("colab_call", {"tool": "run_code_cell", "arguments": {"cellId": status_cell["id"]}})
        print("Raw response from run_code_cell:")
        print(json.dumps(res.data, indent=2))

if __name__ == "__main__":
    asyncio.run(main())
