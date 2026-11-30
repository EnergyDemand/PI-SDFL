"""
Gate-threshold sensitivity: one threshold changed at a time around the default values
(tau_pvr = 0.05, tau_mag = 0.10, epsilon_r2 = 0.02); everything else as in the full gate.
Runs through gate_core.run_one with configuration overrides; the baseline is the
full-gate runs of gate_components/ (seeds 0-9). Evaluation = gate_core.eval_body
(test R2, PVR on the gate probe P0 and on the independent probes P2/P3).

Usage: python threshold_core.py <scenario> <config> <seed>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gate_components"))
import gate_core as GC  # noqa: E402

CONFIGS = {
    "tau_pvr_0.02": dict(tau_pvr=0.02), "tau_pvr_0.10": dict(tau_pvr=0.10),
    "tau_mag_0.05": dict(tau_mag=0.05), "tau_mag_0.20": dict(tau_mag=0.20),
    "eps_r2_0.01": dict(epsilon_r2=0.01), "eps_r2_0.05": dict(epsilon_r2=0.05),
}
SCENARIOS = ["pem_f035", "pem_f050", "wind_clean"]
RUNS_ROOT = os.path.join(HERE, "runs")


def run_dir(scenario, config, seed):
    return GC.run_dir(scenario, "full", seed, os.path.join(RUNS_ROOT, config))


if __name__ == "__main__":
    scn, cfgname, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    GC.run_one(scn, "full", seed, os.path.join(RUNS_ROOT, cfgname), cfg_overrides=CONFIGS[cfgname])
