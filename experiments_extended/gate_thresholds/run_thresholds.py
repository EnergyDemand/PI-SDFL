"""
Run the gate-threshold experiment: 3 scenarios x 6 threshold configurations x 10 seeds,
then the offline replay (threshold_replay.py) and analyze_thresholds.py.
Requires the gate_components runs and the physics_forgetting/data trajectories.

Usage: python run_thresholds.py [--workers 4] [--seeds 0 1 ...] [--dry-run]
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import job_runner as J  # noqa: E402
import threshold_core as TC  # noqa: E402

if __name__ == "__main__":
    a = J.parse_args(__doc__)
    jobs = [(f"{s}/{c}/{sd}", [J.PY, os.path.join(HERE, "threshold_core.py"), s, c, str(sd)])
            for s in TC.SCENARIOS for sd in a.seeds for c in TC.CONFIGS]
    failed = J.run_jobs(jobs, a.workers, os.path.join(HERE, "logs"), a.dry_run)
    if not a.dry_run:
        subprocess.call([J.PY, os.path.join(HERE, "threshold_replay.py")])
        subprocess.call([J.PY, os.path.join(HERE, "analyze_thresholds.py")])
    sys.exit(1 if failed else 0)
