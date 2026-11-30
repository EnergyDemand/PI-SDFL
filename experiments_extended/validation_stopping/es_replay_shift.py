"""
Patience-based early stopping replayed on the recorded no-gate runs of operating_shift/
(lookup of the saved per-round evaluations in trajectory.csv; validation score = R2_macro
from rounds.jsonl; same causal rule as es_replay.py).
Check: patience=None must equal the best body of the always_accept run.

Usage: python es_replay_shift.py
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from es_replay import es_select
HERE = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(os.path.dirname(HERE), "operating_shift", "runs")
CONDS = ["A_shift", "B_shift_late", "C_shift_const", "B4_shift_late_c4", "C4_shift_const_c4"]
rows = []
for c in CONDS:
    for seed in range(10):
        rd = os.path.join(RUNS, c, "always_accept", f"seed_{seed:03d}")
        J = [json.loads(l) for l in open(os.path.join(rd, "rounds.jsonl"))]
        sc = [J[0]["r2_best"]] + [r["R2_macro"] for r in J]
        T = pd.read_csv(os.path.join(rd, "trajectory.csv")).set_index("round")
        best = json.load(open(os.path.join(rd, "eval.json")))["best"]
        for p in (3, 5, None):
            stop, sel = es_select(sc, p)
            r = T.loc[sel]
            rows.append(dict(condition=c, seed=seed, method=f"ES_p{'none' if p is None else p}", stop_round=stop,
                             selected_round=sel, R2=r.cand_R2, PVR_P2=r.cand_PVR_P2, PVR_P3=r.cand_PVR_P3, NEW_R2=r.cand_NEW_R2,
                             check=abs(r.cand_NEW_R2 - best["NEW_R2"]) + abs(r.cand_PVR_P2 - best["PVR_P2"]) if p is None else np.nan))
        for v in ("full", "acc_only"):
            ev = json.load(open(os.path.join(RUNS, c, v, f"seed_{seed:03d}", "eval.json")))
            for b in ("best", "last"):
                rows.append(dict(condition=c, seed=seed, method=f"{v}_{b}", R2=ev[b]["R2"], PVR_P2=ev[b]["PVR_P2"],
                                 PVR_P3=ev[b]["PVR_P3"], NEW_R2=ev[b]["NEW_R2"]))
        ev = json.load(open(os.path.join(RUNS, c, "full", f"seed_{seed:03d}", "eval.json")))["frozen"]
        rows.append(dict(condition=c, seed=seed, method="frozen", R2=ev["R2"], PVR_P2=ev["PVR_P2"], PVR_P3=ev["PVR_P3"], NEW_R2=ev["NEW_R2"]))
os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
L = pd.DataFrame(rows); L.to_csv(os.path.join(HERE, "outputs", "validation_stopping_shift_long.csv"), index=False)
print("max check diff:", L.check.max())
S = L.groupby(["condition", "method"]).agg(R2=("R2", "mean"), R2_sd=("R2", "std"), P2=("PVR_P2", "mean"), P2_sd=("PVR_P2", "std"),
        NEW=("NEW_R2", "mean"), NEW_sd=("NEW_R2", "std"), stop=("stop_round", "mean"), sel=("selected_round", "mean")).reset_index()
S.to_csv(os.path.join(HERE, "outputs", "validation_stopping_shift_summary.csv"), index=False)
print(S.round(4).to_string(index=False))
T = []
for c in CONDS:
    for es in ("ES_p3", "ES_p5"):
        for comp in ("full_best", "full_last"):
            a = L[(L.condition == c) & (L.method == comp)].sort_values("seed"); b = L[(L.condition == c) & (L.method == es)].sort_values("seed")
            for m in ("R2", "PVR_P2", "NEW_R2"):
                x, y = a[m].values, b[m].values
                p = 1.0 if np.allclose(x, y) else wilcoxon(x, y).pvalue
                T.append(dict(condition=c, es=es, comparator=comp, metric=m, comp_mean=x.mean(), es_mean=y.mean(), wilcoxon_p=p))
T = pd.DataFrame(T); T.to_csv(os.path.join(HERE, "outputs", "validation_stopping_shift_paired_tests.csv"), index=False)
print(T[T.wilcoxon_p < 0.05].round(4).to_string(index=False))
