"""
Run the operating-shift experiment: 5 conditions x 4 gate variants x 10 seeds,
then analyze_shift.py.

Usage: python run_shift.py [--workers 4] [--seeds 0 1 ...] [--dry-run]
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import job_runner as J  # noqa: E402

CONDITIONS = ["A_shift", "B_shift_late", "C_shift_const", "B4_shift_late_c4", "C4_shift_const_c4"]
VARIANTS = ["full", "acc_only", "phys_only", "always_accept"]

if __name__ == "__main__":
    a = J.parse_args(__doc__)
    jobs = [(f"{c}/{v}/{sd}", [J.PY, os.path.join(HERE, "shift_core.py"), c, v, str(sd)])
            for c in CONDITIONS for sd in a.seeds for v in VARIANTS]
    failed = J.run_jobs(jobs, a.workers, os.path.join(HERE, "logs"), a.dry_run)
    if not a.dry_run:
        subprocess.call([J.PY, os.path.join(HERE, "analyze_shift.py")])
    sys.exit(1 if failed else 0)
