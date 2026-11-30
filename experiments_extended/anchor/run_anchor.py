"""
Run the anchor experiment: 7 scenarios x 3 anchor levels x 10 seeds. Default-anchor runs of
pem_clean / pem_f035 / pem_f050 / wind_clean (gate_components) and B4_shift_late_c4
(operating_shift) are reused and not rerun. Then analyze_anchor.py and anchor_drift_clean.py.

Usage: python run_anchor.py [--workers 4] [--seeds 0 1 ...] [--dry-run]
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import job_runner as J  # noqa: E402

SCENARIOS = ["wind_clean", "pem_h2", "pem_h0", "B4_shift_late_c4", "pem_f050", "pem_f035", "pem_clean"]
LEVELS = ["anchor_off", "full", "anchor_strong"]
REUSED = {("pem_clean", "full"), ("pem_f035", "full"), ("pem_f050", "full"), ("wind_clean", "full"),
          ("B4_shift_late_c4", "full")}

if __name__ == "__main__":
    a = J.parse_args(__doc__)
    jobs = [(f"{s}/{lv}/{sd}", [J.PY, os.path.join(HERE, "anchor_core.py"), s, lv, str(sd)])
            for s in SCENARIOS for sd in a.seeds for lv in LEVELS if (s, lv) not in REUSED]
    failed = J.run_jobs(jobs, a.workers, os.path.join(HERE, "logs"), a.dry_run)
    if not a.dry_run:
        subprocess.call([J.PY, os.path.join(HERE, "analyze_anchor.py")])
        subprocess.call([J.PY, os.path.join(HERE, "anchor_drift_clean.py")])
    sys.exit(1 if failed else 0)
