"""
Run the client-level deployment evaluation (no training) for all scenarios, then
analyze_client_deployment.py. Requires the main results in results/ and the probes of
probe_evaluation/.

Usage: python run_client_deployment.py [--workers 4] [--dry-run]
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import job_runner as J  # noqa: E402

SCENARIOS = ["pem_clean", "pem_f035", "pem_f050", "wind_clean", "nlr_clean"]

if __name__ == "__main__":
    a = J.parse_args(__doc__)
    jobs = [(s, [J.PY, os.path.join(HERE, "client_eval.py"), s]) for s in SCENARIOS]
    failed = J.run_jobs(jobs, a.workers, os.path.join(HERE, "logs"), a.dry_run)
    if not a.dry_run:
        subprocess.call([J.PY, os.path.join(HERE, "analyze_client_deployment.py")])
    sys.exit(1 if failed else 0)
