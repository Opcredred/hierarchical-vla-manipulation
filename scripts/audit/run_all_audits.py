#!/usr/bin/env python3
"""
scripts/audit/run_all_audits.py
Master Audit Runner: Executes all individual audit scripts in scripts/audit/ on local CPU,
asserting clean execution and zero errors.

Audits executed:
1. scripts/audit/rederive_rlbench.py
2. scripts/audit/rederive_calvin.py
3. scripts/audit/rederive_alfred.py
4. scripts/audit/audit_runtime_cost.py
5. scripts/audit/rederive_paper_numbers.py

Usage:
    python scripts/audit/run_all_audits.py
"""

import os
import sys
import subprocess
import time

sys.stdout.reconfigure(encoding='utf-8')


AUDIT_SCRIPTS = [
    ("RLBench PerAct-18 Re-derivation", "scripts/audit/rederive_rlbench.py"),
    ("CALVIN Split ABC & D Re-derivation", "scripts/audit/rederive_calvin.py"),
    ("ALFRED Closed-Loop & Offline Re-derivation", "scripts/audit/rederive_alfred.py"),
    ("Colab CPU Runtime Cost & Credit Leak Audit", "scripts/audit/audit_runtime_cost.py"),
    ("Paper Numbers Exhaustive Coverage Audit", "scripts/audit/rederive_paper_numbers.py"),
]


def run_all_audits():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    print("=" * 100)
    print("MASTER ADVERSARIAL AUDIT SUITE EXECUTION")
    print(f"Working Directory: {repo_root}")
    print(f"Python Interpreter: {sys.executable}")
    print("=" * 100 + "\n")

    results = []
    overall_start = time.time()

    for title, rel_path in AUDIT_SCRIPTS:
        script_full_path = os.path.join(repo_root, rel_path)
        print(f"[*] RUNNING AUDIT: {title} ({rel_path})...")
        if not os.path.exists(script_full_path):
            print(f"[-] ERROR: Script not found at {script_full_path}")
            results.append((title, rel_path, False, -1, 0.0))
            continue

        start_time = time.time()
        cmd = [sys.executable, script_full_path]
        proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, encoding='utf-8', errors='replace')
        elapsed = time.time() - start_time

        success = (proc.returncode == 0)
        results.append((title, rel_path, success, proc.returncode, elapsed))

        if success:
            print(f"[+] PASSED in {elapsed:.2f}s (exit code 0)\n")
        else:
            print(f"[-] FAILED in {elapsed:.2f}s (exit code {proc.returncode})")
            print("STDERR:\n" + proc.stderr[-2000:])
            print("STDOUT:\n" + proc.stdout[-1000:])
            print("\n")

    overall_elapsed = time.time() - overall_start

    print("=" * 100)
    print("MASTER AUDIT EXECUTION SUMMARY")
    print("=" * 100)
    all_passed = True
    for title, rel_path, success, code, elapsed in results:
        status_str = "PASS" if success else f"FAIL (rc={code})"
        print(f"  [{status_str:12s}] {title:45s} ({elapsed:5.2f}s) -> {rel_path}")
        if not success:
            all_passed = False

    print("-" * 100)
    print(f"Total Audit Execution Time: {overall_elapsed:.2f}s")
    if all_passed:
        print("[+] ALL AUDIT SCRIPTS EXECUTED CLEANLY WITH 0 ERRORS.")
        sys.exit(0)
    else:
        print("[-] ONE OR MORE AUDIT SCRIPTS FAILED.")
        sys.exit(1)


if __name__ == '__main__':
    run_all_audits()
