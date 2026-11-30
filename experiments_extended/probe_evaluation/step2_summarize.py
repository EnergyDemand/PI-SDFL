"""
Probe evaluation, step 2: summarize the step 1 and step 1b outputs.

Usage:  python step2_summarize.py
Output: outputs/probe_eval_summary_table.csv     per dataset x method x probe
        outputs/probe_eval_unit_bounds.csv       approximate unit-level zero-violation bounds
        outputs/probe_eval_paired_tests.csv      PI-SDFL vs each baseline (paired by seed)
        outputs/probe_eval_rank_consistency.csv  Kendall tau of method ranking vs the gate probe

Statistics
- PVR per seed = mean over the probe draws (all draws have the same point count).
- ViolMag per seed = violation-count-weighted mean over draws
  (sum_d ViolMag_d * nviol_d / sum_d nviol_d), i.e. the mean magnitude over all
  violating points, not an equal-weight mean of per-draw averages.
- Mean +/- SD and a seed-level bootstrap 95% CI (10,000 resamples) over 10 seeds.
- Unit-level bounds (Clopper-Pearson one-sided 95%, per seed):
    P0/P1 : unit = one operating context of the gate probe
    P2    : unit = one unique context; contexts repeated across the five draws are
            counted once (from step1b_unique_ctx_*.csv)
    P3    : unit = block of 50 consecutive test samples within a client (PEM: 1)
  These bounds are approximate. They treat units as independent, but contexts drawn
  from chronological NLR/wind test rows can be near-duplicates of neighbouring rows,
  and P0/P1 contexts are fixed quantiles, not random draws. They bound the fraction
  of sampled-type contexts with any violation; they are not a whole-domain guarantee.
- Paired Wilcoxon signed-rank tests (two-sided) across seeds on PVR.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
df = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, "step1_points_*.csv"))))
df["n_viol"] = (df.PVR * df.n_points).round().astype(int)
df["mag_sum"] = df.ViolMag * df.n_viol

# ---------- per-seed values
seed = (df.groupby(["dataset", "method", "probe", "seed"])
          .agg(PVR=("PVR", "mean"), n_viol=("n_viol", "sum"), mag_sum=("mag_sum", "sum"),
               ViolMagMax=("ViolMagMax", "max"), neg_rate=("neg_rate", "mean"),
               k_units=("units_with_viol", "sum"), n_units=("n_units", "sum"),
               n_points=("n_points", "first"))
          .reset_index())
seed["ViolMag"] = np.where(seed.n_viol > 0, seed.mag_sum / seed.n_viol.clip(lower=1), 0.0)

# P2: replace unit counts with the deduplicated-context counts from step1b
uq = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, "step1b_unique_ctx_*.csv"))))
uq = uq.rename(columns={"ctx_with_viol": "k_u", "n_ctx_unique": "n_u"})
seed = seed.merge(uq[["dataset", "method", "probe", "seed", "k_u", "n_u", "n_ctx_sampled", "PVR_unique"]],
                  on=["dataset", "method", "probe", "seed"], how="left")
is_p2 = seed.n_u.notna()
seed.loc[is_p2, "k_units"] = seed.loc[is_p2, "k_u"]
seed.loc[is_p2, "n_units"] = seed.loc[is_p2, "n_u"]
seed["unit_viol_rate"] = seed.k_units / seed.n_units

rng = np.random.default_rng(0)


def boot_ci(x, B=10_000):
    x = np.asarray(x, float)
    if np.allclose(x, x[0]):
        return x[0], x[0]
    m = rng.choice(x, size=(B, len(x)), replace=True).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def cp_upper(k, n, alpha=0.05):
    return 1.0 if k >= n else stats.beta.ppf(1 - alpha, k + 1, n - k)


rows = []
for (ds, me, pr), g in seed.groupby(["dataset", "method", "probe"]):
    lo, hi = boot_ci(g.PVR)
    ub = [cp_upper(int(k), int(n)) for k, n in zip(g.k_units, g.n_units)]
    rows.append(dict(dataset=ds, method=me, probe=pr, n_seeds=len(g),
                     points_per_draw=int(g.n_points.iloc[0]),
                     units_sampled_per_seed=int(g.n_ctx_sampled.iloc[0]) if g.n_ctx_sampled.notna().all()
                     else int(g.n_units.iloc[0]),
                     units_unique_per_seed=int(g.n_units.iloc[0]),
                     PVR_mean=g.PVR.mean(), PVR_sd=g.PVR.std(ddof=1), PVR_ci_lo=lo, PVR_ci_hi=hi,
                     PVR_unique_ctx_mean=g.PVR_unique.mean() if g.PVR_unique.notna().all() else np.nan,
                     ViolMag_mean=g.ViolMag.mean(), ViolMag_sd=g.ViolMag.std(ddof=1),
                     neg_rate_mean=g.neg_rate.mean(),
                     unit_viol_rate_mean=g.unit_viol_rate.mean(),
                     seeds_with_zero_units=int((g.k_units == 0).sum()),
                     total_violating_units=int(g.k_units.sum()),
                     unit_ub95_approx_median=float(np.median(ub)),
                     unit_ub95_approx_max=float(np.max(ub))))
summ = pd.DataFrame(rows)
summ.to_csv(os.path.join(OUT, "probe_eval_summary_table.csv"), index=False)
summ[["dataset", "method", "probe", "units_sampled_per_seed", "units_unique_per_seed",
      "unit_viol_rate_mean", "seeds_with_zero_units", "total_violating_units",
      "unit_ub95_approx_median", "unit_ub95_approx_max"]].to_csv(
    os.path.join(OUT, "probe_eval_unit_bounds.csv"), index=False)

# ---------- paired tests: PI-SDFL vs each other method
tests = []
for (ds, pr), g in seed.groupby(["dataset", "probe"]):
    piv = g.pivot(index="seed", columns="method", values="PVR")
    if "PI-SDFL-full" not in piv:
        continue
    a = piv["PI-SDFL-full"]
    for me in piv.columns:
        if me == "PI-SDFL-full":
            continue
        b = piv[me]
        d = (a - b).dropna()
        p = 1.0 if np.allclose(d, 0) else stats.wilcoxon(d, zero_method="zsplit").pvalue
        tests.append(dict(dataset=ds, probe=pr, comparator=me,
                          PVR_PI_SDFL=a.mean(), PVR_comparator=b.mean(),
                          seeds_PI_SDFL_lower=int((d < 0).sum()), seeds_tied=int((d == 0).sum()),
                          wilcoxon_p=p))
pd.DataFrame(tests).to_csv(os.path.join(OUT, "probe_eval_paired_tests.csv"), index=False)

# ---------- ranking consistency vs original probe
rk = []
for ds, g in summ.groupby("dataset"):
    base = g[g.probe == "P0_original"].set_index("method").PVR_mean
    for pr, h in g.groupby("probe"):
        s = h.set_index("method").PVR_mean.reindex(base.index)
        tau, p = stats.kendalltau(base, s)
        rk.append(dict(dataset=ds, probe=pr, kendall_tau_vs_P0=tau, p=p))
pd.DataFrame(rk).to_csv(os.path.join(OUT, "probe_eval_rank_consistency.csv"), index=False)

# ---------- console view
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
view = summ.pivot_table(index=["dataset", "method"], columns="probe", values="PVR_mean")
print("Mean PVR across seeds\n", view.to_string(float_format=lambda v: f"{v:.6f}"))
