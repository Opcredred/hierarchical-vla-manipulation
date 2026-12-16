# Recovery helper for a running Colab session (docs/HANDOFF.md). Run AFTER interrupting cell 3 of VLA_colab.ipynb:
#     exec(open('/content/drive/MyDrive/VLA-project/repo/colab/recover.py').read())
# then run cell 3 again. By default it does NOT kill jobs (they run in their own sessions and the restarted
# orchestrator re-adopts them). It:
#   (1) prints diagnostics of the running job processes (for the log);
#   (2) makes sure the virtual display :99 is up (a notebook interrupt kills an Xvfb started from the notebook);
#   (3) refreshes /content/repo from Drive (new code);
#   (4) clears the attempt counters of the job-name prefixes in RESET (the orchestrator applies it on start).
# Set KILL_JOBS = True before exec() ONLY for a job verified ON COLAB to be hung (not from the laptop's G: view,
# which can lag by hours; Entry 39).
import os
import subprocess
import time

import psutil

P = '/content/drive/MyDrive/VLA-project'
KILL_JOBS = globals().get('KILL_JOBS', False)
RESET = globals().get('RESET', ['eval_rlbench'])


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True, executable='/bin/bash', timeout=180).stdout


print('==== diagnostics', time.strftime('%Y-%m-%d %H:%M:%S UTC'))
print(sh("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; uptime"))
me = os.getpid()
jobs = []
for p in psutil.process_iter(['pid', 'cmdline', 'status', 'create_time']):
    c = ' '.join(p.info['cmdline'] or [])
    if p.info['pid'] != me and any(k in c for k in ('hvla.orchestrate.run', 'hvla.eval.', 'hvla.train.', 'calvin_vec_eval.sh',
                                                     'rlbench_eval.sh', 'alfred_eval.sh', 'prep_rlbench.sh')):
        jobs.append(p)
        print(f"pid {p.info['pid']:>7} {p.info['status']:>9} up {(time.time() - p.info['create_time']) / 60:6.1f} min  {c[:130]}")
if KILL_JOBS:
    print('==== KILL_JOBS=True: killing', len(jobs), 'processes')
    for p in jobs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    time.sleep(3)
print('==== refreshing /content/repo from Drive')
print(sh(f"rsync -a --delete --exclude __pycache__ {P}/repo/ /content/repo/ && echo refreshed"))
print('==== display :99')
print(sh("bash /content/repo/colab/ensure_display.sh"))
if RESET:
    open(f'{P}/runs/orchestrator/reset.txt', 'w').write('\n'.join(RESET) + '\n')
    print('==== attempt counters will be cleared for:', RESET)
print('done: now run cell 3 again')
