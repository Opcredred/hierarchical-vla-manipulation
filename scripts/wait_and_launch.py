import asyncio
import time
import sys
import fastmcp

URL = "http://127.0.0.1:18766/mcp"

async def main():
    print("ALFRED CPU Runner starting. Connecting to Colab FastMCP bridge...", flush=True)
    async with fastmcp.Client(URL, timeout=120) as c:
        # Step 1: Verify setup_done
        print("Checking setup_done...", flush=True)
        poll_code = """
exec(open('/content/drive/MyDrive/VLA-project/repo/colab/nb.py').read())
print('SETUP_DONE:', setup_done())
"""
        p_res = await c.call_tool('colab_run', {'code': poll_code, 'cell_tag': 'scratch'})
        p_out = p_res.data.get('output', '')
        if 'SETUP_DONE: True' not in p_out:
            print("Setup not marked done yet; exiting.", flush=True)
            return

        print("[SUCCESS] Setup verified done!", flush=True)

        # Step 2: Ensure Orchestrator is running with CPU resources
        print("\nEnsuring orchestrator is running with resources='cpu,prep,net', slots='cpu=2,prep=2'...", flush=True)
        orch_code = """
exec(open('/content/drive/MyDrive/VLA-project/repo/colab/nb.py').read())
if not orch_pids():
    orch_start(resources='cpu,prep,net', slots='cpu=2,prep=2')
else:
    print('Orchestrator already running:', orch_pids())
"""
        o_res = await c.call_tool('colab_run', {'code': orch_code, 'cell_tag': 'scratch'})
        print("orch_start output:\n", o_res.data.get('output', '').strip(), flush=True)

        # Step 3: Monitor ALFRED evaluation progress until complete is True
        print("\nMonitoring ALFRED evaluation rollouts...", flush=True)
        iters = 0
        t0 = time.time()
        max_wait_sec = 12.0 * 3600.0
        while True:
            if time.time() - t0 > max_wait_sec:
                print(f"[TIMEOUT] Reached max wait time ({max_wait_sec / 3600:.1f} h). Exiting.", flush=True)
                sys.exit(1)
            try:
                eval_code = """
import os, glob, json, subprocess

lines = []
expected = {'valid_unseen': 821, 'valid_seen': 820}
completed = {}
for split in ['valid_unseen', 'valid_seen']:
    pat = f'/content/drive/MyDrive/VLA-project/results/alfred/{split}/hierarchical_g_s0/episodes*.jsonl'
    files = glob.glob(pat)
    total = sum(len(open(f).readlines()) for f in files) if files else 0
    sum_path = f'/content/drive/MyDrive/VLA-project/results/alfred/{split}/hierarchical_g_s0/summary.json'
    is_done = False
    if os.path.exists(sum_path):
        try:
            s_data = json.load(open(sum_path))
            is_done = bool(s_data.get('complete', False)) and s_data.get('n_episodes', 0) >= expected[split]
        except Exception:
            pass
    completed[split] = is_done
    lines.append(f"{split}: {total}/{expected[split]} (done={is_done})")

procs = subprocess.getoutput('ps aux | grep -E "alfred_eval|eval.sh" | grep -v grep')
active_workers = len(procs.splitlines()) if procs.strip() else 0

st_files = glob.glob('/content/drive/MyDrive/VLA-project/runs/orchestrator/state_*.json')
failed_jobs = []
for sf in st_files:
    try:
        sd = json.load(open(sf))
        for jn, jv in sd.items():
            if 'eval_alfred' in jn and isinstance(jv, dict) and jv.get('status') in ('failed', 'blocked'):
                failed_jobs.append(f"{jn}:{jv.get('status')}")
    except Exception:
        pass

print("EVAL_PROGRESS | " + " | ".join(lines) + f" | active_workers: {active_workers}" + (f" | FAILED: {failed_jobs}" if failed_jobs else ""))
"""
                e_res = await c.call_tool('colab_run', {'code': eval_code, 'cell_tag': 'scratch'})
                e_out = e_res.data.get('output', '').strip()
                print(e_out, flush=True)

                if "FAILED:" in e_out and ("eval_alfred" in e_out):
                    print("\n[ERROR] Target evaluation jobs failed or blocked in orchestrator state! Exiting.", flush=True)
                    sys.exit(1)

                if "valid_unseen: 821/821 (done=True)" in e_out and "valid_seen: 820/820 (done=True)" in e_out:
                    print("\n[ALL COMPLETE] Both ALFRED seen and unseen hierarchical evaluations finished 100%!", flush=True)
                    stop_code = """
exec(open('/content/drive/MyDrive/VLA-project/repo/colab/nb.py').read())
orch_stop()
"""
                    await c.call_tool('colab_run', {'code': stop_code, 'cell_tag': 'scratch'})
                    print("Orchestrator stopped cleanly.", flush=True)
                    return

            except Exception as e:
                print(f"Eval poll warning: {e}", flush=True)

            iters += 1
            await asyncio.sleep(25)

if __name__ == '__main__':
    asyncio.run(main())
