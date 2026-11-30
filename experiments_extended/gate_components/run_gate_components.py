"""
Run the gate-component experiment: 6 scenarios x 4 gate variants x 10 seeds,
then analyze_gate_components.py.

Usage: python run_gate_components.py [--workers 4] [--seeds 0 1 ...] [--dry-run]
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import job_runner as J  # noqa: E402

SCENARIOS = ["pem_clean", "pem_f025", "pem_f035", "pem_f050", "wind_clean", "nlr_clean"]
VARIANTS = ["full", "acc_only", "phys_only", "always_accept"]

if __name__ == "__main__":
    a = J.parse_args(__doc__)
    jobs = [(f"{s}/{v}/{sd}", [J.PY, os.path.join(HERE, "gate_core.py"), s, v, str(sd)])
            for s in SCENARIOS for sd in a.seeds for v in VARIANTS]
    failed = J.run_jobs(jobs, a.workers, os.path.join(HERE, "logs"), a.dry_run)
    if not a.dry_run:
        subprocess.call([J.PY, os.path.join(HERE, "analyze_gate_components.py")])
    sys.exit(1 if failed else 0)
