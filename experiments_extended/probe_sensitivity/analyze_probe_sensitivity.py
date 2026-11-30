"""
Gate-probe sensitivity analysis: retraining results and replay decision agreement.

Outputs (outputs/):
  probe_sensitivity_retrain_long.csv     run x body (best/last) metrics, incl. baseline = full-gate
                                         gate_components runs, seeds 0-4 (config "original")
  probe_sensitivity_retrain_summary.csv  scenario x gate-probe config: means/SD
  probe_sensitivity_retrain_tests.csv    paired (by seed) Wilcoxon vs the default probe
                                         (n=5: smallest two-sided p = 0.0625)
  probe_sensitivity_replay_agreement.csv scenario x variant x config: decision agreement, flips,
                                         PVR rank correlation
  fig_probe_sensitivity_replay_agreement.png, fig_probe_sensitivity_retrain_pvr.png
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("PROBE_SENS_OUT", os.path.join(HERE, "outputs"))
GATE_RUNS = os.path.join(os.path.dirname(HERE), "gate_components", "runs")
os.makedirs(OUT, exist_ok=True)
CONFIGS = [f"{d}_{n}" for d in ("quantile", "random", "lhs") for n in (50, 250, 1000)] + ["local_250"]
ORDER = ["original"] + CONFIGS
SLABEL = {"pem_f035": "PEM f=0.35", "pem_f050": "PEM f=0.50", "wind_clean": "Wind clean", "pem_clean": "PEM clean"}

# ------------------------------------------------------------------ retraining
rows, acc = [], []


def collect(d, scenario, config, seed):
    ev = json.load(open(os.path.join(d, "eval.json")))
    g = pd.read_csv(os.path.join(d, "gate_log.csv"))
    for body in ("best", "last"):
        rows.append(dict(scenario=scenario, config=config, seed=seed, body=body,
                         n_accepted=int(g.accept.astype(bool).sum()), **ev[body]))
    acc.append(dict(scenario=scenario, config=config, seed=seed, accepts=list(g.accept.astype(bool))))


for done in glob.glob(os.path.join(HERE, "runs", "*", "*", "seed_*", "DONE")):
    d = os.path.dirname(done)
    m = json.load(open(os.path.join(d, "meta.json")))
    collect(d, m["scenario"], m["config"], m["seed"])
for scn in ["pem_f035", "pem_f050", "wind_clean"]:          # baseline: default probe = full-gate runs
    for s in range(5):
        d = os.path.join(GATE_RUNS, scn, "full", f"seed_{s:03d}")
        if os.path.exists(os.path.join(d, "DONE")):
            collect(d, scn, "original", s)
long = pd.DataFrame(rows)
summ, tests = pd.DataFrame(), pd.DataFrame()
if not long.empty:
    long.to_csv(os.path.join(OUT, "probe_sensitivity_retrain_long.csv"), index=False)
    g = long.groupby(["scenario", "config", "body"])
    summ = g[["n_accepted", "R2", "PVR_P0", "PVR_P2", "PVR_P3"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ["n_seeds"] = g.size()
    summ = summ.reset_index()
    summ.to_csv(os.path.join(OUT, "probe_sensitivity_retrain_summary.csv"), index=False)
    t = []
    for (scn, body), h in long.groupby(["scenario", "body"]):
        for met in ["n_accepted", "R2", "PVR_P2"]:
            piv = h.pivot(index="seed", columns="config", values=met)
            if "original" not in piv:
                continue
            for c in CONFIGS:
                if c not in piv:
                    continue
                dd = (piv[c] - piv["original"]).dropna()
                if len(dd) < 3:
                    continue
                p = 1.0 if np.allclose(dd, 0) else stats.wilcoxon(dd, zero_method="zsplit").pvalue
                t.append(dict(scenario=scn, body=body, metric=met, config=c, n=len(dd),
                              original_mean=piv["original"].mean(), config_mean=piv[c].mean(),
                              mean_diff=dd.mean(), seeds_higher=int((dd > 0).sum()),
                              seeds_lower=int((dd < 0).sum()), wilcoxon_p=p))
    tests = pd.DataFrame(t)
    tests.to_csv(os.path.join(OUT, "probe_sensitivity_retrain_tests.csv"), index=False)

# ------------------------------------------------------------------ replay
rp = [pd.read_csv(f) for f in glob.glob(os.path.join(HERE, "replay", "*.csv"))]
agree = pd.DataFrame()
if rp:
    rp = pd.concat(rp, ignore_index=True)
    n_invalid = int((~rp.valid).sum())
    rpv = rp[rp.valid]
    a = []
    for (scn, var), h in rpv.groupby(["scenario", "variant"]):
        for c in CONFIGS:
            dc = h[f"decision_{c}"].astype(bool)
            d0 = h.decision_orig.astype(bool)
            rho = stats.spearmanr(h.pvr_orig, h[f"pvr_{c}"]).correlation if h.pvr_orig.nunique() > 1 else np.nan
            a.append(dict(scenario=scn, variant=var, config=c, candidates=len(h), seeds=h.seed.nunique(),
                          agreement=(dc == d0).mean(),
                          orig_accept_alt_reject=int((d0 & ~dc).sum()),
                          orig_reject_alt_accept=int((~d0 & dc).sum()),
                          accept_rate_orig=d0.mean(), accept_rate_alt=dc.mean(),
                          pvr_spearman=rho, pvr_ratio_median=float(np.median(
                              (h[f"pvr_{c}"] + 1e-4) / (h.pvr_orig + 1e-4)))))
    agree = pd.DataFrame(a)
    agree["n_invalid_rows_excluded"] = n_invalid
    agree.to_csv(os.path.join(OUT, "probe_sensitivity_replay_agreement.csv"), index=False)

# ------------------------------------------------------------------ figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, GRAYL, INK, MUTED, GRID = "#2a78d6", "#9a9a9a", "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK})

if not agree.empty:
    sub = agree[agree.variant == "full"]
    scns = [s for s in SLABEL if s in set(sub.scenario)]
    if scns:
        fig, axes = plt.subplots(1, len(scns), figsize=(2.7 * len(scns) + 1.2, 3.6), sharey=True, squeeze=False)
        for ax, s in zip(axes[0], scns):
            h = sub[sub.scenario == s].set_index("config").reindex(CONFIGS)
            ax.hlines(range(len(CONFIGS)), 0, h.agreement, color=GRID, lw=2)
            ax.plot(h.agreement, range(len(CONFIGS)), "o", color=BLUE, ms=7)
            ax.set_xlim(0, 1.02)
            ax.set_title(SLABEL[s], loc="left", fontsize=9, color=INK)
            ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.set_xlabel("Decision agreement with\noriginal gate probe")
        axes[0, 0].set_yticks(range(len(CONFIGS)), CONFIGS)
        axes[0, 0].invert_yaxis()
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_probe_sensitivity_replay_agreement.png"), dpi=200)
        plt.close(fig)

if not long.empty:
    scns = [s for s in ["pem_f035", "pem_f050", "wind_clean"] if s in set(long.scenario)]
    fig, axes = plt.subplots(1, len(scns), figsize=(2.9 * len(scns) + 1.2, 3.8), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], scns):
        h = long[(long.scenario == s) & (long.body == "best")]
        for j, c in enumerate(ORDER):
            x = h[h.config == c].PVR_P2
            if x.empty:
                continue
            col = GRAYL if c == "original" else BLUE
            ax.plot([x.min(), x.max()], [j, j], color=col, lw=2, solid_capstyle="round")
            ax.plot(x.mean(), j, "o", color=col, ms=7)
        base = h[h.config == "original"].PVR_P2
        if not base.empty:
            ax.axvline(base.mean(), color=GRAYL, lw=1, ls="--")
        ax.set_xlim(left=0)
        ax.set_title(SLABEL[s], loc="left", fontsize=9, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xlabel("PVR on independent held-out\ncontexts (deployed body)")
    axes[0, 0].set_yticks(range(len(ORDER)), ["original"] + CONFIGS)
    axes[0, 0].invert_yaxis()
    fig.text(0.01, 0.99, "Dot = mean over 5 seeds; bar = min–max; dashed = original probe mean",
             va="top", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(OUT, "fig_probe_sensitivity_retrain_pvr.png"), dpi=200)
    plt.close(fig)

