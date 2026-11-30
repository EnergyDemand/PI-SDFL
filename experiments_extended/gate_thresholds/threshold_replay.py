"""
Offline threshold-grid replay (no training).

For each saved gate-component run, the gate rule is re-applied to the recorded candidate
metrics (audit macro R2, worst-client PVR and ViolMag on the gate probe) along the run's
own candidate sequence, for a grid of thresholds, using the PI-SDFL update rules:
  accept = PVR <= tau_pvr and MAG <= tau_mag and R2 >= r2_best - eps
  if accept and R2 > r2_best: r2_best = R2, best = this round
The selected (best) and last-accepted candidates are then looked up in the per-round
trajectory data of physics_forgetting/data (test R2 and independent-probe PVR of
every candidate).

Limitation: the candidate sequence is the one generated under the run's own gate; a
different threshold would change the trajectory after the first differing decision.
The always_accept runs give the unfiltered candidate stream; threshold_core.py
retrains with changed thresholds.
Validation: replaying each full-gate run with the default thresholds must reproduce
every recorded decision and the recorded r2_best sequence.

Output: outputs/thresholds_replay_grid.csv, outputs/thresholds_replay_validation.json
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GATE_RUNS = os.path.join(os.path.dirname(HERE), "gate_components", "runs")
TRAJ = os.path.join(os.path.dirname(HERE), "physics_forgetting", "data")
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
TAU_PVR = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]
TAU_MAG = [0.05, 0.10, 0.20, 0.40]
EPS = [0.005, 0.01, 0.02, 0.05, 0.10]
SCN = ["pem_clean", "pem_f025", "pem_f035", "pem_f050", "wind_clean", "nlr_clean"]


def replay(rec, tp, tm, eps):
    r2_best = float(rec.r2_best.iloc[0])
    best, last, dec, bests = 0, 0, [], []
    for _, x in rec.iterrows():
        bests.append(r2_best)
        a = (x.mono_viol_rate_worst <= tp) and (x.mono_viol_magnitude_worst <= tm) and (x.R2_macro >= r2_best - eps)
        dec.append(bool(a))
        if a:
            last = int(x["round"])
            if x.R2_macro > r2_best:
                r2_best, best = float(x.R2_macro), int(x["round"])
    return dec, bests, best, last


def main():
    val, rows = dict(runs=0, decision_mismatch=0, r2best_mismatch=0, mismatched=[]), []
    for scn in SCN:
        for var in ["full", "always_accept"]:
            for seed in range(10):
                d = os.path.join(GATE_RUNS, scn, var, f"seed_{seed:03d}")
                rec = pd.read_json(os.path.join(d, "rounds.jsonl"), lines=True).sort_values("round")
                tr = pd.read_csv(os.path.join(TRAJ, f"{scn}__{var}__seed_{seed:03d}.csv")).set_index("round")
                if var == "full":
                    dec, bests, _, _ = replay(rec, 0.05, 0.10, 0.02)
                    val["runs"] += 1
                    if dec != list(rec.accept.astype(bool)):
                        val["decision_mismatch"] += 1; val["mismatched"].append(f"{scn}/{seed}")
                    if not np.allclose(bests, rec.r2_best.values, atol=1e-9):
                        val["r2best_mismatch"] += 1
                    _, _, b, l = replay(rec, 0.05, 0.10, 0.02)      # selected bodies == deployed / last body of the run
                    e = json.load(open(os.path.join(d, "eval.json")))
                    if abs(e["best"]["R2"] - tr.loc[b, "cand_R2"]) > 1e-6 or abs(e["last"]["R2"] - tr.loc[l, "cand_R2"]) > 1e-6:
                        val["r2best_mismatch"] += 1; val["mismatched"].append(f"{scn}/{seed} body")
                for tp, tm, eps in itertools.product(TAU_PVR, TAU_MAG, EPS):
                    dec, _, best, last = replay(rec, tp, tm, eps)
                    rows.append(dict(scenario=scn, stream=var, seed=seed, tau_pvr=tp, tau_mag=tm, eps_r2=eps,
                                     n_accepted=int(sum(dec)), best_round=best, last_round=last,
                                     best_R2=tr.loc[best, "cand_R2"], best_PVR_P2=tr.loc[best, "cand_PVR_P2"],
                                     last_R2=tr.loc[last, "cand_R2"], last_PVR_P2=tr.loc[last, "cand_PVR_P2"]))
    val["PASS"] = val["decision_mismatch"] == 0 and val["r2best_mismatch"] == 0
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "thresholds_replay_grid.csv"), index=False)
    json.dump(val, open(os.path.join(OUT, "thresholds_replay_validation.json"), "w"), indent=1)
    print("replay validation:", val)
    return 0 if val["PASS"] else 3


if __name__ == "__main__":
    sys.exit(main())
