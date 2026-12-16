import asyncio
import fastmcp

async def test():
    async with fastmcp.Client('http://127.0.0.1:18766/mcp', timeout=30) as c:
        code = """import subprocess
print("GPU_CHECK:", subprocess.getoutput("nvidia-smi -L"))
"""
        res = await c.call_tool('colab_run', {'code': code, 'cell_tag': 'scratch'})
        print("output:", res.data.get('output'))
        print("errors:", res.data.get('errors'))

if __name__ == '__main__':
    asyncio.run(test())
