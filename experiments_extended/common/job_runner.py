"""
Minimal parallel job runner used by the run_*.py scripts.

Each job is one command (one training run or one replay). Jobs run in separate
processes because the dataset modules keep module-level state. A job that fails
is retried once; persistent failures are listed at the end. Finished runs write
a DONE marker and are skipped when a campaign is restarted.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

PY = sys.executable


def parse_args(description, default_workers=4):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--workers", type=int, default=default_workers, help="parallel processes")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)), help="seeds to run")
    ap.add_argument("--dry-run", action="store_true", help="print the jobs without running them")
    return ap.parse_args()


def run_jobs(jobs, workers, log_dir, dry_run=False):
    """jobs: list of (name, [command args]). Returns the names of persistent failures."""
    if dry_run:
        for name, cmd in jobs:
            print(name, ":", " ".join(cmd))
        print(f"{len(jobs)} jobs")
        return []
    os.makedirs(log_dir, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0")

    def one(job):
        name, cmd = job
        log = os.path.join(log_dir, name.replace("/", "__") + ".log")
        for attempt in (1, 2):
            with open(log, "a") as f:
                f.write(f"\n==== attempt {attempt} {time.strftime('%F %T')}\n")
                f.flush()
                rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            if rc == 0:
                return name, True
        return name, False

    failed = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (name, ok) in enumerate(ex.map(one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {'ok    ' if ok else 'FAILED'} {name}", flush=True)
            if not ok:
                failed.append(name)
    if failed:
        print("Persistent failures:", *failed, sep="\n  ")
    return failed
