import asyncio
import json
import fastmcp

async def main():
    async with fastmcp.Client('http://127.0.0.1:18766/mcp') as c:
        res = await c.call_tool('colab_call', {'tool': 'get_cells', 'arguments': {'includeOutputs': True}})
        for cell in res.data['result']['cells']:
            cid = cell.get('id')
            outs = cell.get('outputs', [])
            first_line = cell.get('source', [''])[0] if cell.get('source') else ''
            print(f"Cell {cid} ({first_line.strip()[:40]}): {len(outs)} output(s)")
            for out in outs:
                print("  ", out)

if __name__ == '__main__':
    asyncio.run(main())
