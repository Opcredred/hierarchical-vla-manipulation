import asyncio
import fastmcp
import json

async def main():
    async with fastmcp.Client("http://127.0.0.1:18766/mcp") as c:
        res = await c.call_tool("colab_call", {"tool": "get_cells", "arguments": {"includeOutputs": True}})
        for cell in res.data.get("result", {}).get("cells", []):
            src = "".join(cell.get("source", []))
            if "mount" in src:
                print("CELL ID:", cell.get("id"))
                print("SOURCE:\n", src)
                print("OUTPUTS:\n", json.dumps(cell.get("outputs", []), indent=2))

asyncio.run(main())
