import asyncio
import fastmcp

async def main():
    async with fastmcp.Client("http://127.0.0.1:18766/mcp", timeout=120) as c:
        res = await c.call_tool("colab_call", {"tool": "run_code_cell", "arguments": {"cellId": "pdGYnQER1XGw"}})
        print("RESULT:", res.data)

asyncio.run(main())
