"""
Run the order / warm-start / ring-size / participation experiment and the randomized traversal.

  python run_order_scale.py --validate   default-configuration runs through order_core.py (seed 0)
                                         and the identity-permutation runs of random_order.py, then
                                         the equivalence checks (requires gate_components and
                                         operating_shift runs)
  python run_order_scale.py              all configurations (Parts A-D) x variants x seeds and the
                                         randomized traversal runs, then the analyses

Options: [--workers 4] [--seeds 0 1 ...] [--dry-run]
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import job_runner as J  # noqa: E402

RANDOM = [("pem_clean", ("full",)), ("pem_f050", ("full", "acc_only")), ("B", ("full", "acc_only")),
          ("B4", ("full", "acc_only")), ("wind_clean", ("full",)), ("nlr_clean", ("full",))]

if __name__ == "__main__":
    validate = "--validate" in sys.argv
    if validate:
        sys.argv.remove("--validate")
    a = J.parse_args(__doc__)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gate_components"))
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "operating_shift"))
    import order_core as OC  # noqa: E402

    core = os.path.join(HERE, "order_core.py")
    rnd = os.path.join(HERE, "random_order.py")
    if validate:
        jobs = [(f"{n}/{v}/0", [J.PY, core, n, v, "0"]) for n, s in OC.CONFIGS.items() if s["part"] == "V"
                for v in s["variants"]]
        failed = J.run_jobs(jobs, a.workers, os.path.join(HERE, "logs"), a.dry_run)
        if not a.dry_run:
            subprocess.call([J.PY, os.path.join(HERE, "validate_order_core.py")])
            env = dict(os.environ, RANDOM_ORDER_IDENTITY="1")
            for b in ("pem_f050", "B", "wind_clean", "nlr_clean"):
                subprocess.call([J.PY, rnd, b, "full", "0"], env=env)
            subprocess.call([J.PY, rnd, "VALIDATE"], env=env)
            subprocess.call([J.PY, rnd, "VALIDATE_WN"], env=env)
        sys.exit(1 if failed else 0)

    jobs = [(f"{n}/{v}/{sd}", [J.PY, core, n, v, str(sd)]) for sd in a.seeds
            for n, s in OC.CONFIGS.items() if s["part"] != "V" for v in s["variants"]]
    jobs += [(f"random/{b}/{v}/{sd}", [J.PY, rnd, b, v, str(sd)]) for b, vs in RANDOM for sd in a.seeds for v in vs]
    failed = J.run_jobs(jobs, a.workers, os.path.join(HERE, "logs"), a.dry_run)
    if not a.dry_run:
        subprocess.call([J.PY, os.path.join(HERE, "analyze_order_scale.py")])
        subprocess.call([J.PY, os.path.join(HERE, "analyze_random_order.py")])
    sys.exit(1 if failed else 0)
