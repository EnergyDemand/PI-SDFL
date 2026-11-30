"""
Gate-threshold analysis: retraining results per threshold configuration vs the default
thresholds (full-gate runs of gate_components/, seeds 0-9), paired Wilcoxon tests,
replay-grid summary and figures.

Outputs (outputs/): thresholds_runs_long.csv, thresholds_paired_tests.csv,
thresholds_summary.csv, thresholds_replay_summary.csv, fig_thresholds_*.png/.pdf
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import plot_style as PS  # noqa: E402
from plot_style import plt  # noqa: E402
import threshold_core as TC  # noqa: E402

OUT = os.environ.get("THRESHOLDS_OUT", os.path.join(HERE, "outputs"))
os.makedirs(OUT, exist_ok=True)
GATE_RUNS = os.path.join(os.path.dirname(HERE), "gate_components", "runs")
ORDER = ["tau_pvr_0.02", "default", "tau_pvr_0.10", "tau_mag_0.05", "tau_mag_0.20", "eps_r2_0.01", "eps_r2_0.05"]
TEX = {"default": "Default", "tau_pvr_0.02": r"$\tau_{\mathrm{PVR}}$ = 0.02", "tau_pvr_0.10": r"$\tau_{\mathrm{PVR}}$ = 0.10",
       "tau_mag_0.05": r"$\tau_{\mathrm{mag}}$ = 0.05", "tau_mag_0.20": r"$\tau_{\mathrm{mag}}$ = 0.20",
       "eps_r2_0.01": r"$\varepsilon_{R^2}$ = 0.01", "eps_r2_0.05": r"$\varepsilon_{R^2}$ = 0.05"}
SLAB = {"pem_f035": "PEM, $f$ = 0.35", "pem_f050": "PEM, $f$ = 0.50", "wind_clean": "Wind, clean"}


def pval(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.allclose(a - b, 0):
        return 1.0
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return 1.0


def load():
    rows = []
    for scn in TC.SCENARIOS:
        for cfg in ["default"] + list(TC.CONFIGS):
            for seed in range(10):
                d = os.path.join(GATE_RUNS, scn, "full", f"seed_{seed:03d}") if cfg == "default" else TC.run_dir(scn, cfg, seed)
                if not os.path.exists(os.path.join(d, "DONE")):
                    continue
                ev, me = json.load(open(os.path.join(d, "eval.json"))), json.load(open(os.path.join(d, "meta.json")))
                r = dict(scenario=scn, config=cfg, seed=seed, n_accepted=me["n_accepted"])
                for b in ("best", "last"):
                    for k in ("R2", "PVR_P0", "PVR_P2", "PVR_P3"):
                        r[f"{b}_{k}"] = ev[b][k]
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    df = load()
    df.to_csv(os.path.join(OUT, "thresholds_runs_long.csv"), index=False)
    tests = []
    for scn in TC.SCENARIOS:
        base = df[(df.scenario == scn) & (df.config == "default")].set_index("seed")
        for cfg in TC.CONFIGS:
            x = df[(df.scenario == scn) & (df.config == cfg)].set_index("seed")
            s = sorted(set(x.index) & set(base.index))
            for k in ("n_accepted", "best_R2", "best_PVR_P2", "last_R2", "last_PVR_P2"):
                tests.append(dict(scenario=scn, config=cfg, metric=k, n=len(s), default_mean=base.loc[s, k].mean(),
                                  config_mean=x.loc[s, k].mean(), mean_diff=float((x.loc[s, k] - base.loc[s, k]).mean()),
                                  seeds_higher=int((x.loc[s, k] > base.loc[s, k]).sum()),
                                  seeds_lower=int((x.loc[s, k] < base.loc[s, k]).sum()), p=pval(x.loc[s, k], base.loc[s, k])))
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(OUT, "thresholds_paired_tests.csv"), index=False)
    summ = df.groupby(["scenario", "config"]).agg(["mean", "std"]).drop(columns="seed", level=0)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(os.path.join(OUT, "thresholds_summary.csv"), index=False)

    # figure 1: retraining, per scenario: accepted, deployed R2, deployed PVR, last PVR (mean ± SD)
    mets = [("n_accepted", "Accepted rounds /20"), ("best_R2", r"$R^2$ (deployed)"),
            ("best_PVR_P2", "PVR deployed (indep.)"), ("last_PVR_P2", "PVR last trusted (indep.)")]
    fig, axes = plt.subplots(len(TC.SCENARIOS), 4, figsize=(PS.FIG_WIDE, 2.1 * len(TC.SCENARIOS)), constrained_layout=True)
    for i, scn in enumerate(TC.SCENARIOS):
        for j, (k, yl) in enumerate(mets):
            ax = axes[i, j]
            for xi, cfg in enumerate(ORDER):
                v = df[(df.scenario == scn) & (df.config == cfg)][k]
                if len(v):        # individual seeds (small dots) + mean (bar); no SD bars (they cross 0)
                    col = "#0072B2" if cfg == "default" else "#4D4D4D"
                    jit = (np.arange(len(v)) - (len(v) - 1) / 2) * 0.04
                    ax.scatter(xi + jit, v, s=5, color=col, alpha=0.45, linewidths=0)
                    ax.plot([xi - 0.28, xi + 0.28], [v.mean()] * 2, color=col, linewidth=1.8)
            ax.set_xticks(range(len(ORDER)))
            ax.set_xticklabels([TEX[c] for c in ORDER] if i == len(TC.SCENARIOS) - 1 else [], rotation=55, ha="right", fontsize=6.5)
            ax.set_ylabel(yl, fontsize=7.5)
            PS.style_axis(ax)
        axes[i, 0].set_title(SLAB[scn], fontsize=8.5, loc="left")
    PS.save_figure(fig, OUT, "fig_thresholds_retraining")

    # replay grid summary (if present)
    rp = os.path.join(OUT, "thresholds_replay_grid.csv")
    if os.path.exists(rp):
        g = pd.read_csv(rp)
        s = g.groupby(["scenario", "stream", "tau_pvr", "tau_mag", "eps_r2"])[
            ["n_accepted", "best_R2", "best_PVR_P2", "last_R2", "last_PVR_P2"]].mean().reset_index()
        s.to_csv(os.path.join(OUT, "thresholds_replay_summary.csv"), index=False)
        scns = sorted(g.scenario.unique())
        fig, axes = plt.subplots(2, len(scns), figsize=(PS.FIG_WIDE * 1.3, 4.2), constrained_layout=True)
        cols = {0.005: "#E69F00", 0.01: "#CC79A7", 0.02: "#0072B2", 0.05: "#009E73", 0.10: "#D55E00"}
        for j, scn in enumerate(scns):
            x = s[(s.scenario == scn) & (s.stream == "always_accept") & (s.tau_mag == 0.10)]
            for e, c in cols.items():
                y = x[x.eps_r2 == e].sort_values("tau_pvr")
                axes[0, j].plot(y.tau_pvr, y.n_accepted, marker="o", markersize=3, color=c, linewidth=1.2, label=rf"$\varepsilon_{{R^2}}$ = {e}")
                axes[1, j].plot(y.tau_pvr, y.last_PVR_P2, marker="o", markersize=3, color=c, linewidth=1.2)
            for ax in axes[:, j]:
                ax.axvline(0.05, color="0.6", linestyle=":", linewidth=0.9); PS.style_axis(ax)
            axes[0, j].set_title({"pem_clean": "PEM, clean", "pem_f025": "PEM, $f$ = 0.25", "pem_f035": "PEM, $f$ = 0.35",
                                  "pem_f050": "PEM, $f$ = 0.50", "wind_clean": "Wind, clean", "nlr_clean": "NLR, clean"}[scn], fontsize=8)
            axes[1, j].set_xlabel(r"$\tau_{\mathrm{PVR}}$")
        axes[0, 0].set_ylabel("Accepted /20\n(no-gate candidate stream)")
        axes[1, 0].set_ylabel("PVR last accepted (indep.)")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0))
        PS.save_figure(fig, OUT, "fig_thresholds_replay_grid")


if __name__ == "__main__":
    main()
