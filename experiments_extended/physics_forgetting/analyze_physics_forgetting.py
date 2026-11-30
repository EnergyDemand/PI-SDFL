"""
Physics forgetting: per-round accuracy and physical-violation rate on the independent
held-out-context probe P2 for all sequential methods, evaluated with one protocol
(pooled-head test R2; PVR on P2, which is never used for training or gating).

Inputs:
  runs_baselines/<ds>/<method>/seed_*/traj_eval.csv       (Vanilla-Seq, CWC, PI-Vanilla-Seq)
  data/<ds>_clean__{full,always_accept}__seed_*.csv       (PI-SDFL trusted body; PI-SDFL without gate)
Outputs (outputs/):
  physics_forgetting_traj.csv     seed-level, per round
  physics_forgetting_seed.csv     per seed: V_r0, V_T, F_phys(T), F_max, dA(T), masked fraction
  physics_forgetting_summary.csv  per method: mean and SD of the per-seed values
  physics_forgetting_tests.csv    Wilcoxon, PI-SDFL vs each method, final V_T
  fig_physics_forgetting_wind, fig_physics_forgetting_pem
Definitions: V_r = PVR on P2 after round r; reference round r0 = 1 (first completed ring);
F_phys(r) = max(0, V_r - V_r0); thresholds delta_V = delta_A = 0.005.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REV, "common"))
import plot_style as PS  # noqa: E402
from plot_style import plt  # noqa: E402

TRAJ_DIR = HERE
OUT = os.path.join(HERE, "outputs"); os.makedirs(OUT, exist_ok=True)
R0, DV, DA = 1, 0.005, 0.005
METHODS = [  # key, label, colour, linestyle, marker
    ("Vanilla-Sequential", "Vanilla-Seq", "#E69F00", "-", "s"),
    ("CWC", "CWC", "#56B4E9", "-", "D"),
    ("PI-Vanilla-Sequential", "PI-Vanilla-Seq", "#009E73", "-", "^"),
    ("PI-SDFL (no gate)", "PI-SDFL without gate", "#D55E00", "--", "v"),
    ("PI-SDFL", "PI-SDFL", "#0072B2", "-", "o"),
]


def load():
    b = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(TRAJ_DIR, "runs_baselines", "*", "*", "seed_*", "traj_eval.csv"))])
    parts = [b[["ds", "method", "seed", "round", "R2", "PVR_P0", "PVR_P2"]]]
    for ds in ("pem", "wind"):
        for var, name in (("full", "PI-SDFL"), ("always_accept", "PI-SDFL (no gate)")):
            d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(TRAJ_DIR, "data", f"{ds}_clean__{var}__seed_*.csv"))])
            parts.append(pd.DataFrame(dict(ds=ds, method=name, seed=d.seed, round=d["round"], R2=d.trusted_R2,
                                           PVR_P0=d.trusted_PVR_P0, PVR_P2=d.trusted_PVR_P2)))
    a = pd.concat(parts, ignore_index=True)
    n = a.groupby(["ds", "method"]).seed.nunique()
    assert (n == 10).all(), n
    assert a.groupby(["ds", "method", "seed"]).size().eq(21).all()
    return a


def summarize(a):
    rows = []
    for (ds, m, s), g in a.groupby(["ds", "method", "seed"]):
        g = g.set_index("round").sort_index()
        post = g.loc[R0 + 1:]
        F = (post.PVR_P2 - g.loc[R0, "PVR_P2"]).clip(lower=0)
        dA = post.R2 - g.loc[R0, "R2"]
        masked = (F > DV) & (dA >= -DA)
        rows.append(dict(ds=ds, method=m, seed=s, V_r0=g.loc[R0, "PVR_P2"], V_T=g.loc[20, "PVR_P2"],
                         F_T=F.iloc[-1], F_max=F.max(), A_r0=g.loc[R0, "R2"], A_T=g.loc[20, "R2"], dA_T=dA.iloc[-1],
                         masked_frac=masked.mean(), any_masked=masked.any(), PVR_P0_T=g.loc[20, "PVR_P0"]))
    return pd.DataFrame(rows)


def tests(sd):
    rows = []
    for ds in ("wind", "pem"):
        p = sd[sd.ds == ds].pivot(index="seed", columns="method", values="V_T")
        for m, *_ in METHODS[:-1]:
            rows.append(dict(ds=ds, other=m, V_T_PISDFL=p["PI-SDFL"].mean(), V_T_other=p[m].mean(),
                             wins=int((p["PI-SDFL"] < p[m]).sum()), p_wilcoxon=wilcoxon(p["PI-SDFL"], p[m]).pvalue))
    return pd.DataFrame(rows)


def figure(a, ds, stem):
    m = a[a.ds == ds].groupby(["method", "round"])[["R2", "PVR_P2"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(PS.FIG_WIDE, 2.6), layout="constrained")
    for ax, col, ylab, lab in ((axes[0], "R2", r"Test $R^2$", "(a)"),
                               (axes[1], "PVR_P2", "Violation rate $V_r$\n(held-out-context probe)", "(b)")):
        for key, name, c, ls, mk in METHODS:
            s = m.loc[key, col]
            ax.plot(s.index, s.values, color=c, ls=ls, lw=1.5 if key == "PI-SDFL" else 1.2, marker=mk, ms=2.6,
                    markevery=2, label=name, zorder=3 if key == "PI-SDFL" else 2)
        ax.axvspan(-0.4, R0, color="0.93", lw=0, zorder=0)
        ax.set_xlim(-0.4, 20.4); ax.set_xticks(range(0, 21, 4))
        ax.set_xlabel("Communication round"); ax.set_ylabel(ylab)
        PS.style_axis(ax); PS.panel_label(ax, lab)
    axes[1].set_ylim(bottom=0)
    if ds == "pem":
        axes[0].set_ylim(0.97, 0.995)
    for ax in axes:
        ax.text(0.3, 0.97, "warm\nstart", transform=ax.get_xaxis_transform(), fontsize=6.5, color="0.4",
                ha="center", va="top")
    if ds == "pem":
        w = m.xs(0, level="round")["R2"]
        axes[0].annotate(f"round 0: $R^2$ = {w.min():.3f}–{w.max():.3f} (off scale)", xy=(1.3, 0.9712),
                         fontsize=6.5, color="0.4")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=len(l), frameon=False, fontsize=7.5, handlelength=2.4)
    PS.save_figure(fig, OUT, stem)


if __name__ == "__main__":
    a = load()
    a.to_csv(os.path.join(OUT, "physics_forgetting_traj.csv"), index=False)
    sd = summarize(a)
    sd.to_csv(os.path.join(OUT, "physics_forgetting_seed.csv"), index=False)
    agg = sd.groupby(["ds", "method"]).agg(["mean", "std"]).drop(columns="seed")
    agg.columns = [f"{x}_{y}" for x, y in agg.columns]
    agg.to_csv(os.path.join(OUT, "physics_forgetting_summary.csv"))
    t = tests(sd); t.to_csv(os.path.join(OUT, "physics_forgetting_tests.csv"), index=False)
    pd.set_option("display.width", 250)
    print(agg[[c for c in agg.columns if c.endswith("_mean")]].round(4)); print(t.round(4))
    figure(a, "wind", "fig_physics_forgetting_wind")
    figure(a, "pem", "fig_physics_forgetting_pem")
