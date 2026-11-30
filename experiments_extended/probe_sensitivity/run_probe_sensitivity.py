"""
Run the gate-probe sensitivity experiment:
  retraining: 3 scenarios x 10 gate-probe configurations x 5 seeds (full gate);
  replay:     full-gate and no-gate gate_components runs, seeds 0-4, of 4 scenarios;
then analyze_probe_sensitivity.py. Requires the gate_components runs.

Usage: python run_probe_sensitivity.py [--workers 4] [--seeds 0 1 2 3 4] [--dry-run]
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import job_runner as J  # noqa: E402

TRAIN_SCENARIOS = ["wind_clean", "pem_f035", "pem_f050"]
CONFIGS = [f"{d}_{n}" for d in ("quantile", "random", "lhs") for n in (50, 250, 1000)] + ["local_250"]
REPLAY_SCENARIOS = ["pem_f035", "pem_f050", "wind_clean", "pem_clean"]

if __name__ == "__main__":
    a = J.parse_args(__doc__)
    seeds = [s for s in a.seeds if s < 5]
    jobs = [(f"train/{s}/{c}/{sd}", [J.PY, os.path.join(HERE, "probe_sensitivity_core.py"), s, c, str(sd)])
            for s in TRAIN_SCENARIOS for sd in seeds for c in CONFIGS]
    jobs += [(f"replay/{s}/{v}/{sd}", [J.PY, os.path.join(HERE, "probe_replay.py"), s, v, str(sd)])
             for s in REPLAY_SCENARIOS for v in ("full", "always_accept") for sd in seeds]
    failed = J.run_jobs(jobs, a.workers, os.path.join(HERE, "logs"), a.dry_run)
    if not a.dry_run:
        subprocess.call([J.PY, os.path.join(HERE, "analyze_probe_sensitivity.py")])
    sys.exit(1 if failed else 0)
