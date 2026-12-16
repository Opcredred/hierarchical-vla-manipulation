"""Resumable orchestrator: runs the job registry (hvla/orchestrate/jobs.py) to completion, restartably, on the laptop
or on Google Colab (decisions D11, D12, D13).

Guarantees:
  * at most one job per resource runs at a time (gpu = training, cpu = simulator evaluation / data prep,
    net = downloads). `--resources` restricts which resources THIS process serves, so two Colab sessions
    (L4 GPU + cheap CPU) can split the work; each keeps its own state file;
  * a job whose final artefact exists is never re-run, and a dependency is satisfied when ITS artefact exists
    (file-based, so it works across sessions);
  * state (runs/orchestrator/state_<resources>.json) survives crashes, reboots and Colab disconnects. On restart,
    jobs left 'running' are adopted only if their process is alive ON THE SAME HOST; otherwise relaunched. Every
    job resumes from its own checkpoints / finished chains / partial downloads;
  * failures are retried (max 3 attempts); dependants of permanently failed jobs are marked blocked;
  * runs/orchestrator/hold.txt: job-name prefixes not to start (pause switch);
    runs/orchestrator/reset.txt: job-name prefixes whose attempt counters are cleared (consumed);
  * disk guard: no new job is launched while free space is below the margins (laptop C:/D:, Colab local disk);
  * the registry is re-read every cycle, so new jobs can be appended while running.
Laptop: scripts/run_all.ps1 / stop_all.ps1 / status.ps1.
Colab:  python -m hvla.orchestrate.run --resources gpu,cpu   (see colab/VLA_colab.ipynb)
"""
import argparse
import glob
import importlib
import json
import os
import socket
import subprocess
import sys
import time

import psutil

from hvla import paths

ROOT = paths.PROJECT
STATE_DIR = os.path.join(ROOT, "runs", "orchestrator")
MAX_ATTEMPTS = 3
HOST = socket.gethostname()
ENV = dict(os.environ, HF_HOME=paths.HF_HOME, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
DISK_MIN_GB = ({"/content": 15.0} if paths.PLATFORM == "colab" else
               {"C:\\": 8.0, "D:\\": 5.0} if paths.PLATFORM == "windows" else {"/": 5.0})
HOLD = os.path.join(STATE_DIR, "hold.txt")
RESET = os.path.join(STATE_DIR, "reset.txt")


def log(msg, tag=""):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [{HOST}{tag}] {msg}"
    print(line, flush=True)
    with open(os.path.join(STATE_DIR, "orchestrator.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def alive(pid):
    try:
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def kill_group(pid):
    """Kill a job and all its children (jobs start in their own session on Linux, so pgid == pid)."""
    if not pid:
        return
    try:
        if os.name == "nt":
            parent = psutil.Process(pid)
            for c in parent.children(recursive=True):
                c.kill()
            parent.kill()
        else:
            os.killpg(pid, 9)
    except (ProcessLookupError, psutil.NoSuchProcess, PermissionError):
        pass


def held():
    if not os.path.exists(HOLD):
        return []
    return [l.strip() for l in open(HOLD) if l.strip() and not l.startswith("#")]


def apply_resets(st, by_name=None):
    """reset.txt: clear attempt counters of failed/blocked/pending jobs with these name prefixes. A DONE job is
    re-queued too, but only if its final artefact is no longer valid (e.g. results set aside after a harness fix,
    Entry 42); running jobs are never touched."""
    if not os.path.exists(RESET):
        return
    prefixes = [l.strip() for l in open(RESET) if l.strip() and not l.startswith("#")]
    try:
        os.remove(RESET)
    except OSError:
        pass
    for name, s in st.items():
        if not any(name.startswith(p) for p in prefixes):
            continue
        if s.get("status") in ("failed", "blocked", "pending"):
            s.update(status="pending", attempts=0)
            log(f"{name}: reset (attempts cleared) by reset.txt")
        elif s.get("status") == "done" and by_name and name in by_name and not by_name[name]["done"]():
            s.update(status="pending", attempts=0)
            log(f"{name}: re-queued by reset.txt (was done, final artefact no longer valid)")


def disk_low():
    low = []
    for drive, need in DISK_MIN_GB.items():
        if os.path.exists(drive):
            free = psutil.disk_usage(drive).free / 1e9
            if free < need:
                low.append(f"{drive} {free:.1f} GB free (< {need} GB)")
    return low


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resources", default="gpu,cpu,net,prep", help="comma-separated resources this process serves")
    ap.add_argument("--exit-when-idle", action="store_true", help="exit when no job of my resources can run any more")
    ap.add_argument("--slots", default="", help="parallel slots per resource, e.g. cpu=2,gpu=2 (default 1 each); "
                                                 "does not change the state file (Entry 43)")
    a = ap.parse_args()
    mine = [r for r in a.resources.split(",") if r]
    tag = "|" + ",".join(mine)
    os.makedirs(STATE_DIR, exist_ok=True)
    state_path = os.path.join(STATE_DIR, f"state_{'-'.join(mine)}.json")
    lock = os.path.join(STATE_DIR, f"orchestrator_{'-'.join(mine)}.pid")
    if os.path.exists(lock):
        try:
            host, pid = open(lock).read().split()
            if host == HOST and alive(int(pid)) and int(pid) != os.getpid():
                sys.exit(f"orchestrator for {mine} already running (pid {pid})")
        except ValueError:
            pass
    open(lock, "w").write(f"{HOST} {os.getpid()}")
    st = json.load(open(state_path)) if os.path.exists(state_path) else {}
    # slot ids: "<resource>" for the first slot, "<resource>#<k>" for extra parallel slots (--slots, Entry 43)
    mult = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.slots.split(",") if "=" in kv}
    running = {(r if k == 1 else f"{r}#{k}"): None for r in mine for k in range(1, mult.get(r, 1) + 1)}

    def slot_res(slot):
        return slot.split("#")[0]

    def free_slot(res):
        return next((sl for sl, n in running.items() if slot_res(sl) == res and n is None), None)
    overflow = []   # adopted jobs whose slot was already taken: still watched until they exit (never started so)
    procs = {}
    import hvla.orchestrate.jobs as J
    registry = {j["name"]: j["resource"] for j in J.build_jobs()}
    for name, s in st.items():
        if s.get("status") == "running":
            # the CURRENT registry decides the slot: a state entry keeps the resource of its first launch, which went
            # stale when RLBench evals moved cpu -> prep (Entry 38) and made an adopted job overwrite another's slot
            res = registry.get(name, s.get("resource"))
            s["resource"] = res
            if s.get("host") == HOST and s.get("pid") and alive(s["pid"]) and res in mine:
                sl = free_slot(res)
                if sl is not None:
                    running[sl] = name
                    log(f"adopted running job {name} (pid {s['pid']}) into slot {sl}", tag)
                else:
                    overflow.append(name)
                    log(f"adopted running job {name} (pid {s['pid']}) as overflow: all {res} slots held", tag)
            else:
                s["status"] = "pending"
                log(f"job {name} was interrupted; will resume", tag)

    def save():
        tmp = state_path + ".tmp"
        json.dump(st, open(tmp, "w"), indent=1)
        os.replace(tmp, state_path)

    save()
    while True:
        importlib.reload(J)
        jobs = [j for j in J.build_jobs()]
        by_name = {j["name"]: j for j in jobs}
        apply_resets(st, by_name)
        for j in jobs:
            if j["resource"] not in mine:
                continue
            s = st.setdefault(j["name"], {"status": "pending", "attempts": 0, "resource": j["resource"]})
            if s["status"] not in ("done", "running") and j["done"]():
                s.update(status="done", finished=time.time())
                log(f"{j['name']}: complete", tag)
            elif s["status"] == "done" and j.get("session_local") and not j["done"]():
                # artefact lives on this session's local disk (staging), gone after a runtime change -> redo
                s.update(status="pending", attempts=0)
                log(f"{j['name']}: session-local artefact missing (new runtime) -> pending", tag)
        # stall watchdog: a running job whose progress files (job["heartbeat"] globs) have not changed for
        # job["stall_min"] minutes is killed; it then counts as a failed attempt and is retried (Entry 38: a CALVIN
        # eval hung at simulator start-up for 2.6 h without exiting)
        for res, name in list(running.items()):
            if name is None or name not in by_name or not by_name[name].get("heartbeat"):
                continue
            j, s = by_name[name], st[name]
            last = max([s.get("started", time.time())] +
                       [os.path.getmtime(f) for g in j["heartbeat"] for f in glob.glob(g) if os.path.exists(f)])
            if time.time() - last > 60 * j.get("stall_min", 30):
                log(f"{name}: STALLED (no progress for {(time.time() - last) / 60:.0f} min) -> killing process group", tag)
                kill_group(s.get("pid"))
        # finished processes (slot holders and adopted overflow jobs)
        for res, name in list(running.items()) + [(None, n) for n in overflow]:
            if name is None:
                continue
            s, p = st[name], procs.get(name)
            finished = (p.poll() is not None) if p is not None else (not alive(s.get("pid", -1)))
            if finished:
                rc = p.returncode if p is not None else None
                if res is None:
                    overflow.remove(name)
                else:
                    running[res] = None
                procs.pop(name, None)
                if name in by_name and by_name[name]["done"]():
                    s.update(status="done", finished=time.time(), rc=rc)
                    log(f"{name}: DONE (rc={rc}, {(time.time() - s.get('started', time.time())) / 3600:.2f} h)", tag)
                else:
                    s["attempts"] = s.get("attempts", 0) + 1
                    s["status"] = "failed" if s["attempts"] >= MAX_ATTEMPTS else "pending"
                    log(f"{name}: exited rc={rc} without its final artefact -> {s['status']} "
                        f"(attempt {s['attempts']}/{MAX_ATTEMPTS}); log: runs/orchestrator/logs/{name}.log", tag)
        low = disk_low()
        if low:
            log("DISK GUARD: not launching new jobs: " + "; ".join(low), tag)
        hold = held()
        runnable_left = False
        for slot in ([] if low else list(running)):
            if running[slot] is not None:
                runnable_left = True
                continue
            for j in jobs:
                if j["resource"] != slot_res(slot):
                    continue
                s = st[j["name"]]
                if s["status"] != "pending":
                    continue
                if any(j["name"].startswith(h) for h in hold):
                    continue
                deps_done = [by_name[d]["done"]() if d in by_name else True for d in j["deps"]]
                dep_failed = [st.get(d, {}).get("status") in ("failed", "blocked") for d in j["deps"]]
                if any(dep_failed) and not all(deps_done):
                    s["status"] = "blocked"
                    log(f"{j['name']}: blocked (a dependency failed)", tag)
                    continue
                runnable_left = True
                if not all(deps_done):
                    continue
                os.makedirs(os.path.join(STATE_DIR, "logs"), exist_ok=True)
                lf = open(os.path.join(STATE_DIR, "logs", f"{j['name']}.log"), "a", encoding="utf-8")
                lf.write(f"\n===== {time.strftime('%Y-%m-%dT%H:%M:%S')} {HOST} start (attempt {s.get('attempts', 0) + 1}) =====\n"
                         f"{' '.join(j['cmd'])}\n")
                lf.flush()
                kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
                p = subprocess.Popen(j["cmd"], cwd=ROOT, env=ENV, stdout=lf, stderr=subprocess.STDOUT, **kw)
                procs[j["name"]] = p
                running[slot] = j["name"]
                s.update(status="running", pid=p.pid, host=HOST, started=time.time())
                log(f"started {j['name']} (pid {p.pid}) in slot {slot}", tag)
                break
        save()
        if a.exit_when_idle and not runnable_left and all(v is None for v in running.values()):
            log("no runnable jobs left for my resources; exiting", tag)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
