"""
Summary of the early-stopping replay vs the gate variants of gate_components/
(deployed best body and last body). Paired Wilcoxon tests by seed.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(os.path.dirname(HERE), "gate_components", "runs")
SC = ["pem_clean", "pem_f025", "pem_f035", "pem_f050", "wind_clean", "nlr_clean"]
rows = []
for s in SC:
    for o in json.load(open(os.path.join(HERE, "outputs", f"es_{s}.json"))):
        rows.append(dict(scenario=s, seed=o["seed"], method=f"ES_p{o['patience']}", R2=o["R2"], PVR_P2=o["PVR_P2"],
                         PVR_P3=o["PVR_P3"], stop_round=o["stop_round"], selected_round=o["selected_round"]))
    for v in ["full", "acc_only", "phys_only"]:
        for seed in range(10):
            ev = json.load(open(os.path.join(RUNS, s, v, f"seed_{seed:03d}", "eval.json")))
            for body in ("best", "last"):
                rows.append(dict(scenario=s, seed=seed, method=f"{v}_{body}", R2=ev[body]["R2"],
                                 PVR_P2=ev[body]["PVR_P2"], PVR_P3=ev[body]["PVR_P3"]))
L = pd.DataFrame(rows); L.to_csv(os.path.join(HERE, "outputs", "validation_stopping_long.csv"), index=False)
S = L.groupby(["scenario", "method"]).agg(R2_mean=("R2", "mean"), R2_sd=("R2", "std"), P2_mean=("PVR_P2", "mean"),
        P2_sd=("PVR_P2", "std"), P3_mean=("PVR_P3", "mean"), P3_sd=("PVR_P3", "std"),
        stop_mean=("stop_round", "mean"), sel_mean=("selected_round", "mean")).reset_index()
S.to_csv(os.path.join(HERE, "outputs", "validation_stopping_summary.csv"), index=False)
T = []
for s in SC:
    for es in ["ES_p3", "ES_p5", "ES_pnone"]:
        for comp in ["full_best", "full_last", "acc_only_best"]:
            a = L[(L.scenario == s) & (L.method == comp)].sort_values("seed")
            b = L[(L.scenario == s) & (L.method == es)].sort_values("seed")
            for m in ["R2", "PVR_P2", "PVR_P3"]:
                x, y = a[m].values, b[m].values
                d = x - y
                p = 1.0 if np.allclose(d, 0) else wilcoxon(x, y, zero_method="wilcox").pvalue
                T.append(dict(scenario=s, es=es, comparator=comp, metric=m, comp_mean=x.mean(), es_mean=y.mean(),
                              seeds_comp_higher=int((d > 0).sum()), seeds_tied=int(np.isclose(d, 0).sum()), wilcoxon_p=p))
pd.DataFrame(T).to_csv(os.path.join(HERE, "outputs", "validation_stopping_paired_tests.csv"), index=False)
pd.set_option("display.width", 200)
print(S[S.method.isin(["ES_p3", "ES_p5", "ES_pnone", "full_best", "full_last", "acc_only_best"])].round(4).to_string(index=False))
t = pd.DataFrame(T); print(t[(t.wilcoxon_p < 0.05)].round(4).to_string(index=False))
