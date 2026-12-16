"""Notebook helpers for VLA_colab.ipynb (agent- and human-driven; RESEARCH_LOG Entry 41).

Every function returns within seconds: long work (setup, orchestrator) runs as background processes in their own
sessions (setsid), so the kernel stays free for the next cell, a notebook interrupt kills nothing, and an MCP call
never blocks behind a running cell. Loaded by each notebook cell from Drive (fresh every time, so code updates need
no notebook edit):
    exec(open('/content/drive/MyDrive/VLA-project/repo/colab/nb.py').read())
"""
import glob
import json
import os
import subprocess
import time

P = '/content/drive/MyDrive/VLA-project'
SETUP_OUT = '/content/setup.out'
ORCH_OUT = '/content/orch_gpu.out'
GONE_MARK = '/content/.orch_gone_ticks'


def _sh(cmd, timeout=90):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, executable='/bin/bash', timeout=timeout)
    return (r.stdout + r.stderr).strip()


def _procs(pattern):
    import psutil
    me = os.getpid()
    out = []
    for p in psutil.process_iter(['pid', 'cmdline', 'create_time']):
        c = p.info['cmdline'] or []
        if p.info['pid'] != me and c and pattern in ' '.join(c):
            if pattern == 'colab/setup.sh' or 'bash' not in os.path.basename(c[0]):
                out.append(p)
    return out


def gpu_runtime():
    return subprocess.run('nvidia-smi', shell=True, capture_output=True).returncode == 0


# ---- setup -----------------------------------------------------------------------------------------------------
def setup_done():
    """setup.sh finished this session (marker written at its end, whichever way it was started)."""
    return os.path.exists('/content/.setup_done') or (
        os.path.exists(SETUP_OUT) and 'SETUP DONE' in open(SETUP_OUT, errors='replace').read())


def setup_start(envs='calvin rlbench alfred'):
    """Start colab/setup.sh in the background (idempotent: no-op if done or running)."""
    if setup_done():
        return print('setup already done this session')
    if _procs('colab/setup.sh'):
        return print('setup already running; poll with setup_status()')
    subprocess.Popen(f'setsid nohup bash {P}/repo/colab/setup.sh {envs} > {SETUP_OUT} 2>&1 < /dev/null &',
                     shell=True, executable='/bin/bash')
    print('setup started (~10-25 min); poll with setup_status()')


def setup_status(wait_s=0, lines=8):
    """Print setup progress; optionally wait up to wait_s (<=100) for it to finish."""
    t0 = time.time()
    while wait_s and not setup_done() and time.time() - t0 < min(wait_s, 100):
        time.sleep(5)
    state = 'DONE' if setup_done() else ('running' if _procs('colab/setup.sh') else 'not running')
    print('setup:', state)
    if os.path.exists(SETUP_OUT):
        steps = [l for l in open(SETUP_OUT, errors='replace').read().splitlines() if l.startswith('===')]
        print('  last step:', steps[-1] if steps else '-')
        print(_sh(f'tail -n {lines} {SETUP_OUT}'))


# ---- orchestrator ----------------------------------------------------------------------------------------------
def orch_pids():
    return [p.info['pid'] for p in _procs('hvla.orchestrate.run')]


def orch_start(resources=None, slots=None):
    """Start the orchestrator in the background with the HF_TOKEN secret (idempotent).
    slots: parallel slots per resource (Entry 43). The GPU runtime default runs 2 trainings, 2 CALVIN evals and
    2 RLBench/ALFRED evals side by side (12 vCPU, 23 GB VRAM; training alone uses ~2 GB)."""
    if orch_pids():
        return print('orchestrator already running, pid', orch_pids())
    if not setup_done():
        return print('setup not done yet: run setup_start() / setup_status() first')
    env = os.environ.copy()
    try:
        from google.colab import userdata
        env['HF_TOKEN'] = userdata.get('HF_TOKEN')
    except Exception as e:  # noqa: BLE001
        print('no HF_TOKEN secret (HF downloads may be throttled):', type(e).__name__)
    resources = resources or ('gpu,cpu,prep,net' if gpu_runtime() else 'net')
    slots = slots if slots is not None else ('gpu=2,cpu=1,prep=1' if gpu_runtime() else '')
    subprocess.Popen(f'source /content/repo/colab/vars.sh && cd $HVLA_PROJECT && setsid nohup python3 -m '
                     f'hvla.orchestrate.run --resources {resources} --slots "{slots}" --exit-when-idle >> {ORCH_OUT} 2>&1 < /dev/null &',
                     shell=True, executable='/bin/bash', env=env)
    time.sleep(3)
    if os.path.exists(GONE_MARK):
        os.remove(GONE_MARK)
    print('orchestrator started, resources', resources, 'slots', slots, 'pid', orch_pids())


def orch_stop():
    """Stop ONLY the orchestrator process; running jobs keep going (own sessions) and are re-adopted on restart."""
    import signal
    pids = orch_pids()
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    time.sleep(3)
    print('stopped orchestrator', pids, '| still running:', orch_pids())


def refresh_code(reset=None, restart=True):
    """Pull new code Drive repo -> /content/repo, ensure the X display, optionally clear attempt counters
    (reset = list of job-name prefixes), and restart the orchestrator so run.py changes take effect."""
    print(_sh(f'rsync -a --delete --exclude __pycache__ {P}/repo/ /content/repo/ && echo code refreshed'))
    print(_sh('bash /content/repo/colab/ensure_display.sh'))
    if reset:
        open(f'{P}/runs/orchestrator/reset.txt', 'w').write('\n'.join(reset) + '\n')
        print('attempt counters will be cleared for', reset)
    if restart:
        orch_stop()
        orch_start()


# ---- status / keep-alive ---------------------------------------------------------------------------------------
def status(auto_release=True, log_lines=4):
    """One-screen status. Also the keep-alive tick (the colab bridge runs it periodically). With auto_release, the
    runtime is released (stops CU billing) once the orchestrator has been gone for 2 consecutive ticks after it was
    started in this session, i.e. the queue finished or it crashed (same policy as colab/keepalive.py)."""
    print(time.strftime('%Y-%m-%d %H:%M:%S UTC'), '| host', os.uname().nodename,
          '| GPU' if gpu_runtime() else '| CPU runtime')
    print(_sh("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null;"
              " df -h --output=avail /content | tail -1 | xargs echo '/content free:'; uptime"))
    print('setup:', 'DONE' if setup_done() else ('running' if _procs('colab/setup.sh') else 'not started'))
    pids = orch_pids()
    print('orchestrator:', f'alive pid {pids}' if pids else 'NOT running')
    for f in sorted(glob.glob(f'{P}/runs/orchestrator/state_*.json')):
        try:
            st = json.load(open(f))
        except Exception as e:  # noqa: BLE001
            print(' ', f, e)
            continue
        counts = {}
        for v in st.values():
            counts[v['status']] = counts.get(v['status'], 0) + 1
        print(f"  {os.path.basename(f)}: {counts}")
        for k, v in st.items():
            if v['status'] in ('running', 'failed', 'blocked'):
                el = f" {(time.time() - v['started']) / 3600:.1f} h" if v.get('started') and v['status'] == 'running' else ''
                print(f"    {v['status']:8s} {k}{el} (attempts {v.get('attempts', 0)})")
    if log_lines and os.path.exists(f'{P}/runs/orchestrator/orchestrator.log'):
        print(_sh(f'tail -n {log_lines} {P}/runs/orchestrator/orchestrator.log'))
    if auto_release and os.path.exists(ORCH_OUT):  # the orchestrator was started this session
        prev = int(open(GONE_MARK).read() or 0) if os.path.exists(GONE_MARK) else 0
        ticks = 0 if pids else prev + 1
        open(GONE_MARK, 'w').write(str(ticks))
        if ticks >= 2:
            print('orchestrator gone for 2 ticks -> releasing the runtime (stops CU billing)')
            from google.colab import runtime
            runtime.unassign()
        elif ticks == 1:
            print('WARNING: orchestrator not running; the runtime will be RELEASED at the next status tick unless it '
                  'is restarted (orch_start()) or status(auto_release=False) is used')
