"""
Anchor effect in the clean component ablation (controlled PEM benchmark, results/pem/final):
relative parameter drift of the final shared body from the warm-start body, and deployed R2,
for PI-SDFL-full vs PI-SDFL-no-anchor (10 seeds, paired Wilcoxon tests).
The warm-start body is the final_body of Frozen-Reference (same warm-start construction and seed).

Outputs (outputs/): anchor_drift_clean_per_seed.csv, anchor_drift_clean_summary.csv
"""
import json
import os

import pandas as pd
import torch
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.environ.get("PI_SDFL_ROOT", os.path.dirname(os.path.dirname(HERE)))
R = os.path.join(PROJECT, "results", "pem", "final")
OUT = os.path.join(HERE, "outputs")


def flat(p):
    s = torch.load(p, map_location="cpu", weights_only=False)
    return torch.cat([v.flatten().float() for k, v in sorted(s.items()) if torch.is_tensor(v) and v.dtype.is_floating_point])


rows = []
for m in ["PI-SDFL-full", "PI-SDFL-no-anchor"]:
    for s in range(10):
        w = flat(os.path.join(R, "Frozen-Reference", f"seed_{s:03d}", "final_body.pt"))
        b = flat(os.path.join(R, m, f"seed_{s:03d}", "final_body.pt"))
        fm = json.load(open(os.path.join(R, m, f"seed_{s:03d}", "final_metrics.json")))
        rows.append(dict(method=m, seed=s, drift=((b - w).norm() / w.norm()).item(), R2=fm["global_R2"]))
df = pd.DataFrame(rows)
os.makedirs(OUT, exist_ok=True)
df.to_csv(os.path.join(OUT, "anchor_drift_clean_per_seed.csv"), index=False)
f, n = df[df.method == "PI-SDFL-full"], df[df.method == "PI-SDFL-no-anchor"]
out = dict(drift_full=f.drift.mean(), drift_full_sd=f.drift.std(), drift_noanchor=n.drift.mean(), drift_noanchor_sd=n.drift.std(),
           drift_reduction_pct=100 * (1 - f.drift.mean() / n.drift.mean()), drift_p=wilcoxon(f.drift.values, n.drift.values).pvalue,
           R2_full=f.R2.mean(), R2_noanchor=n.R2.mean(), R2_p=wilcoxon(f.R2.values, n.R2.values).pvalue)
pd.Series(out).to_csv(os.path.join(OUT, "anchor_drift_clean_summary.csv"))
print(pd.Series(out))
