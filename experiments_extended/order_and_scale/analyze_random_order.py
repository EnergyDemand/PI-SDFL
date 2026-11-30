"""
Randomized traversal vs the default (fixed) order and vs the alternative fixed orders.
Inputs: runs_random/R_*/<variant>/seed_*/ (eval.json, meta.json, rounds.jsonl, call_log.csv),
        outputs/order_scale_runs_long.csv (default configuration + Part A/B per seed; run
        analyze_order_scale.py first).
Outputs: outputs/random_order_runs_long.csv, random_order_summary.csv, random_order_paired_tests.csv
"""
import glob, json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "outputs")
rows = []
for f in sorted(glob.glob(os.path.join(HERE, "runs_random", "R_*", "*", "seed_*", "DONE"))):
    d = os.path.dirname(f); m = json.load(open(os.path.join(d, "meta.json"))); e = json.load(open(os.path.join(d, "eval.json")))
    rec = pd.read_json(os.path.join(d, "rounds.jsonl"), lines=True)
    cl = pd.read_csv(os.path.join(d, "call_log.csv"))
    bad = set(cl.loc[cl["corrupted"].astype(bool), "round"]) if "corrupted" in cl.columns else set()
    acc_c = int(rec[rec["round"].isin(bad)].accept.astype(bool).sum()) if bad else np.nan
    # corrupted rounds in which the corrupted client trained last, and how many of those were accepted
    cc = cl[cl["corrupted"].astype(bool) & (cl["pos"] == 3)]
    last_pos_corr = int(len(cc)) if bad else np.nan
    acc_last = int(rec[rec["round"].isin(set(cc["round"]))].accept.astype(bool).sum()) if bad else np.nan
    r = dict(base=m["base"], variant=m["variant"], seed=m["seed"], n_accepted=m["n_accepted"], acc_corrupt=acc_c,
             rounds_corrupted_last=last_pos_corr, acc_corrupt_last=acc_last,
             best_R2=e["best"]["R2"], best_PVR_P2=e["best"]["PVR_P2"], last_R2=e["last"]["R2"], last_PVR_P2=e["last"]["PVR_P2"],
             best_NEW_R2=e["best"].get("NEW_R2", np.nan), last_NEW_R2=e["last"].get("NEW_R2", np.nan))
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "random_order_runs_long.csv"), index=False)
L = pd.read_csv(os.path.join(OUT, "order_scale_runs_long.csv"))
P = L[L.part == "default"]
A = L[L.part.isin(["A", "B"])]
M = ["n_accepted", "acc_corrupt", "rounds_corrupted_last", "acc_corrupt_last", "best_R2", "best_PVR_P2", "last_R2", "last_PVR_P2", "best_NEW_R2", "last_NEW_R2"]
summ, tests = [], []
for (b, v), g in R.groupby(["base", "variant"]):
    p = P[(P.base == b) & (P.variant == v)].set_index("seed")
    alt = A[(A.base == b) & (A.variant == v)].groupby("config")
    row = dict(base=b, variant=v, n_seeds=len(g))
    for k in M:
        if g[k].notna().any():
            row[f"{k}_random_mean"], row[f"{k}_random_std"] = g[k].mean(), g[k].std(ddof=1)
            if k not in L.columns:       # random-only descriptors (no paired comparison)
                continue
            row[f"{k}_default_mean"] = p[k].mean() if k in p else np.nan
            means = alt[k].mean() if len(A[(A.base == b) & (A.variant == v)]) else pd.Series(dtype=float)
            row[f"{k}_fixed_min"], row[f"{k}_fixed_max"] = (means.min(), means.max()) if len(means) else (np.nan, np.nan)
            s = sorted(set(g.seed) & set(p.index))
            x, y = g.set_index("seed").loc[s, k].values, p.loc[s, k].values
            ok = ~(np.isnan(x) | np.isnan(y))
            pv = wilcoxon(x[ok], y[ok]).pvalue if ok.sum() >= 5 and np.any(x[ok] != y[ok]) else 1.0
            tests.append(dict(base=b, variant=v, metric=k, n=int(ok.sum()), default_mean=y[ok].mean(), random_mean=x[ok].mean(),
                              mean_diff=x[ok].mean() - y[ok].mean(), p=pv))
    summ.append(row)
pd.DataFrame(summ).to_csv(os.path.join(OUT, "random_order_summary.csv"), index=False)
pd.DataFrame(tests).to_csv(os.path.join(OUT, "random_order_paired_tests.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
S = pd.DataFrame(summ)
print(S[["base", "variant", "n_seeds"] + [c for c in S.columns if c.endswith(("random_mean", "default_mean", "fixed_min", "fixed_max"))
      and c.split("_random")[0].split("_default")[0].split("_fixed")[0] in ("n_accepted", "best_R2", "last_PVR_P2")]].round(4).to_string())
T = pd.DataFrame(tests); print(T[T.p < 0.05].round(4).to_string())
