import asyncio
import sys
import json
import fastmcp

URL = "http://127.0.0.1:18766/mcp"

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

async def run_code(code_str, tag="scratch"):
    async with fastmcp.Client(URL, timeout=120) as c:
        r = await c.call_tool("colab_run", {"code": code_str, "cell_tag": tag})
        out = r.data.get("output", "")
        errs = r.data.get("errors", [])
        if out:
            print(out)
        if errs:
            print("ERRORS:", errs)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "-e":
            asyncio.run(run_code(sys.argv[2]))
        elif sys.argv[1] == "-f":
            with open(sys.argv[2], "r", encoding="utf-8") as f:
                asyncio.run(run_code(f.read()))
        else:
            print("Usage: colab_ctl.py -e 'code' OR colab_ctl.py -f file.py")
