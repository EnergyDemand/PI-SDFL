"""
Client-level deployment analysis: each client's own head vs the pooled-head benchmark.

Outputs (outputs/): client_deployment_per_client_long.csv, client_deployment_reproduction_check.csv,
client_deployment_per_seed.csv, client_deployment_per_client_summary.csv,
client_deployment_tables.md, fig_client_deployment.png/.pdf
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import plot_style as PS  # noqa: E402
from plot_style import plt  # noqa: E402

OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
SCN = ["pem_clean", "pem_f035", "pem_f050", "wind_clean", "nlr_clean"]
SLAB = {"pem_clean": "PEM, clean", "pem_f035": "PEM, f = 0.35", "pem_f050": "PEM, f = 0.50",
        "wind_clean": "Wind", "nlr_clean": "NLR"}
METH = ["PI-SDFL-full", "Vanilla-Sequential", "PI-Vanilla-Sequential", "CWC", "FedAvg", "Frozen-Reference",
        "Local-only", "Centralized"]
MLAB = {"PI-SDFL-full": "PI-SDFL", "Vanilla-Sequential": "Vanilla", "PI-Vanilla-Sequential": "PI-Vanilla",
        "CWC": "CWC", "FedAvg": "FedAvg", "Frozen-Reference": "Frozen-Ref.", "Local-only": "Local-only",
        "Centralized": "Centralized*"}
CCOL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]


def ms(x, d=3):
    x = pd.Series(x).dropna()
    return "–" if x.empty else (f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}")


def main():
    d = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(HERE, "data", "*.csv")))
    d.to_csv(os.path.join(OUT, "client_deployment_per_client_long.csv"), index=False)
    rep = d.groupby("scenario")[["repro_dR2", "repro_dPVR_P0"]].max()
    rep.to_csv(os.path.join(OUT, "client_deployment_reproduction_check.csv"))
    s = d.groupby(["scenario", "method", "seed"]).agg(
        pooled_R2=("pooled_R2", "first"), pooled_RMSE=("pooled_RMSE", "first"), pooled_PVR_P2=("pooled_PVR_P2", "first"),
        own_R2_macro=("own_R2", "mean"), own_R2_worst=("own_R2", "min"), own_RMSE_macro=("own_RMSE", "mean"),
        own_RMSE_worst=("own_RMSE", "max"), own_PVR_P2_macro=("own_PVR_P2", "mean"),
        own_PVR_P2_worst=("own_PVR_P2", "max"), own_PVR_P0_macro=("own_PVR_P0", "mean")).reset_index()
    s.to_csv(os.path.join(OUT, "client_deployment_per_seed.csv"), index=False)
    pc = d.groupby(["scenario", "method", "client"])[["own_R2", "own_RMSE", "own_MAE", "own_PVR_P2", "y_test_std", "n_test"]].agg(
        ["mean", "std"])
    pc.columns = [f"{a}_{b}" for a, b in pc.columns]
    pc.reset_index().to_csv(os.path.join(OUT, "client_deployment_per_client_summary.csv"), index=False)

    # main table
    L = ["## Client-level deployment: each client's own head", "",
         "Per-client numbers = each client's own head on its own test split (reproduction of per_client_metrics.csv: "
         f"max |dR2| {rep.repro_dR2.max():.1e}, max |dPVR| {rep.repro_dPVR_P0.max():.1e}). Independent PVR = held-out-context "
         "probe P2. Pooled head = head fitted on all clients' calibration data (benchmark protocol of the main results). "
         "*Centralized has one shared pooled head (reference only). Local-only saves no body, so no independent PVR. "
         "RMSE in dataset units. Mean ± SD over 10 seeds.", "",
         "| Dataset | Method | Pooled-head R² (benchmark) | Own-head R², client mean | Own-head R², worst client | Own-head RMSE, client mean | Own-head PVR (indep.), client mean | Own-head PVR (indep.), worst client | Pooled-head PVR (indep.) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for scn in SCN:
        for m in METH:
            x = s[(s.scenario == scn) & (s.method == m)]
            if x.empty:
                continue
            L.append(f"| {SLAB[scn]} | {MLAB[m]} | {ms(x.pooled_R2)} | {ms(x.own_R2_macro)} | {ms(x.own_R2_worst)} | "
                     f"{ms(x.own_RMSE_macro, 2)} | {ms(x.own_PVR_P2_macro)} | {ms(x.own_PVR_P2_worst)} | {ms(x.pooled_PVR_P2)} |")
    # per-client PI-SDFL table
    L += ["", "PI-SDFL per client (own head):", "",
          "| Dataset | Client | n test | Test-target SD | R² | RMSE | MAE | PVR (indep.) |", "|---|---|---|---|---|---|---|---|"]
    for scn in SCN:
        for c in range(1, 5):
            x = d[(d.scenario == scn) & (d.method == "PI-SDFL-full") & (d.client == c)]
            L.append(f"| {SLAB[scn]} | {c} | {int(x.n_test.iloc[0])} | {x.y_test_std.iloc[0]:.2f} | {ms(x.own_R2)} | "
                     f"{ms(x.own_RMSE, 2)} | {ms(x.own_MAE, 2)} | {ms(x.own_PVR_P2)} |")
    L += ["", "Note: NLR client 1 has negative R² with low RMSE because its test segment has very little target variance "
          "(see test-target SD); RMSE/MAE are therefore reported next to R²."]
    open(os.path.join(OUT, "client_deployment_tables.md"), "w").write("\n".join(L) + "\n")

    # figure: per-client own-head R2 and independent PVR, main methods, PEM clean / wind / NLR
    meths = ["PI-SDFL-full", "Vanilla-Sequential", "PI-Vanilla-Sequential", "CWC", "FedAvg", "Local-only"]
    scns = ["pem_clean", "wind_clean", "nlr_clean"]
    fig, axes = plt.subplots(2, 3, figsize=(PS.FIG_WIDE, 4.6), constrained_layout=True)
    for j, scn in enumerate(scns):
        for i, (k, yl) in enumerate([("own_R2", r"$R^2$ (own head)"), ("own_RMSE", "RMSE (own head)") if scn == "nlr_clean"
                                     else ("own_PVR_P2", "PVR (own head, indep. probe)")]):
            ax = axes[i, j]
            for xi, m in enumerate(meths):
                for c in range(1, 5):
                    v = d[(d.scenario == scn) & (d.method == m) & (d.client == c)][k].dropna()
                    if len(v):
                        ax.errorbar(xi + (c - 2.5) * 0.15, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=3.2, color=CCOL[c - 1],
                                    elinewidth=0.8, capsize=0, label=f"Client {c}" if (xi == 0 and i == 0 and j == 0) else None)
                pr = s[(s.scenario == scn) & (s.method == m)]["pooled_R2" if k == "own_R2" else "pooled_PVR_P2"].dropna()
                if len(pr) and k != "own_RMSE":
                    ax.plot([xi - 0.35, xi + 0.35], [pr.mean()] * 2, color="0.25", linewidth=1.0,
                            label="Pooled head (benchmark)" if (xi == 0 and i == 0 and j == 0) else None)
            ax.set_xticks(range(len(meths)))
            ax.set_xticklabels([MLAB[m] for m in meths] if i == 1 else [], rotation=40, ha="right")
            ax.set_ylabel(yl if j == 0 or k == "own_RMSE" else "")
            PS.style_axis(ax)
        axes[0, j].set_title(SLAB[scn], fontsize=8.5)
    axes[0, 2].set_ylim(-1.5, 1.05)
    axes[0, 1].set_ylim(0.55, 0.95)
    for ax, l in zip(axes.ravel(), "abcdef"):
        PS.panel_label(ax, f"({l})")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    PS.save_figure(fig, OUT, "fig_client_deployment")
    print("\n".join(L))


if __name__ == "__main__":
    main()
