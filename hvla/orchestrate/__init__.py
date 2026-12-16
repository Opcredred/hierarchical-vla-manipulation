"""Resumable job orchestration (PI decision D11: all compute must survive stop/reboot).

jobs.py  declarative, breadth-first registry of every training/evaluation job (decision D10)
run.py   runner: one GPU job + one CPU-evaluation job at a time, persistent state, skip-if-done,
         adopt-or-restart after a crash/reboot, retries. Start/stop with scripts/run_all.ps1 / stop_all.ps1.
"""
