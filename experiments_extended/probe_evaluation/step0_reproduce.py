"""
Probe evaluation, step 0: reproduce the reported global R2 and PVR from the saved checkpoints.

Usage:  python step0_reproduce.py pem|nlr|wind
Output: outputs/step0_reproduce_<dataset>.csv
"""
import os
import sys
import json

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_common as PC

name = sys.argv[1]
D = PC.load_dataset(name)
C, U = D["C"], D["U"]
print(f"[{name}] device={U.DEVICE}  probe={tuple(D['x_probe'].shape)}  eval={D['Xe'].shape}")

rows = []
for method, seed, bp, use_pi, rdir in PC.list_runs(D):
    C.set_seed(seed)
    m, _ = PC.rebuild_eval_model(D, bp, seed, use_pi)
    gm = C.evaluate_model(m, D["Xe"], D["ye"], D["Ie"], D["std"],
                          D["I_probe"], D["x_probe"], U.DEVICE)
    rep = json.load(open(os.path.join(rdir, "final_metrics.json")))
    rows.append(dict(
        method=method, seed=seed,
        R2_rep=rep["global_R2"], R2_new=gm["R2"],
        PVR_rep=rep["global_mono_viol_rate"], PVR_new=gm["mono_viol_rate"],
        MAG_rep=rep["global_mono_viol_magnitude"], MAG_new=gm["mono_viol_magnitude"],
    ))

df = pd.DataFrame(rows)
df["dR2"] = (df.R2_new - df.R2_rep).abs()
df["dPVR"] = (df.PVR_new - df.PVR_rep).abs()
os.makedirs(os.path.join(PC.OUT_ROOT, "outputs"), exist_ok=True)
df.to_csv(os.path.join(PC.OUT_ROOT, "outputs", f"step0_reproduce_{name}.csv"), index=False)

summ = df.groupby("method").agg(
    R2_rep=("R2_rep", "mean"), R2_new=("R2_new", "mean"), max_dR2=("dR2", "max"),
    PVR_rep=("PVR_rep", "mean"), PVR_new=("PVR_new", "mean"), max_dPVR=("dPVR", "max"),
    n=("seed", "count"))
pd.set_option("display.width", 200)
print(summ.round(5).to_string())
