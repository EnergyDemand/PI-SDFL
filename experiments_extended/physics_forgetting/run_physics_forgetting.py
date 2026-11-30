"""
Run the physics-forgetting evaluation:
  per-round trajectories of all gate_components runs (eval_trajectories.py; no training),
  baseline reruns with per-round checkpoints (baseline_trajectories.py; PEM and wind, 3 methods),
then analyze_physics_forgetting.py. Requires the gate_components runs and the main results.

Usage: python run_physics_forgetting.py [--workers 4] [--seeds 0 1 ...] [--dry-run]
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import job_runner as J  # noqa: E402

SCENARIOS = ["pem_clean", "pem_f025", "pem_f035", "pem_f050", "wind_clean", "nlr_clean"]
VARIANTS = ["full", "acc_only", "phys_only", "always_accept"]
BASELINES = ["Vanilla-Sequential", "CWC", "PI-Vanilla-Sequential"]

if __name__ == "__main__":
    a = J.parse_args(__doc__)
    jobs = [(f"traj/{s}/{v}/{sd}", [J.PY, os.path.join(HERE, "eval_trajectories.py"), s, v, str(sd)])
            for s in SCENARIOS for v in VARIANTS for sd in a.seeds]
    jobs += [(f"baseline/{d}/{m}/{sd}", [J.PY, os.path.join(HERE, "baseline_trajectories.py"), d, m, str(sd)])
             for sd in a.seeds for d in ("wind", "pem") for m in BASELINES]
    failed = J.run_jobs(jobs, a.workers, os.path.join(HERE, "logs"), a.dry_run)
    if not a.dry_run:
        subprocess.call([J.PY, os.path.join(HERE, "analyze_physics_forgetting.py")])
    sys.exit(1 if failed else 0)
