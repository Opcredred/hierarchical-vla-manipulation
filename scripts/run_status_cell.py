import asyncio
import json
import warnings
warnings.filterwarnings("ignore")
from fastmcp import Client

URL = "http://127.0.0.1:18766/mcp"

async def main():
    async with Client(URL, timeout=130) as c:
        print("Calling colab_run for status...")
        res = await c.call_tool("colab_run", {"code": "", "cell_tag": "status"})
        print("=== STATUS OUTPUT ===")
        print(res.data.get("output", ""))
        if res.data.get("errors"):
            print("=== ERRORS ===")
            print(res.data.get("errors"))

if __name__ == "__main__":
    asyncio.run(main())
