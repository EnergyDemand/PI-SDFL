"""
Anchor analysis: anchor levels x scenarios. Outcome metrics, parameter drift (candidate and
accepted model), forgetting of the warm-start client, paired tests vs the default anchor,
figures. Default-anchor runs are taken from gate_components/ (pem_clean, f035, f050, wind)
and operating_shift/ (B4).

Outputs (outputs/): anchor_runs_long.csv, anchor_drift_long.csv, anchor_trajectories_long.csv,
anchor_summary.csv, anchor_paired_tests.csv, fig_anchor_outcomes, fig_anchor_drift_trajectories
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REV, "common"))
import plot_style as PS  # noqa: E402
from plot_style import plt  # noqa: E402

OUT = os.environ.get("ANCHOR_OUT", os.path.join(HERE, "outputs"))
os.makedirs(OUT, exist_ok=True)
SCN = ["pem_h0", "pem_clean", "pem_h2", "pem_f035", "pem_f050", "B4_shift_late_c4", "wind_clean"]
SLAB = {"pem_h0": "PEM H0\n(homogeneous)", "pem_clean": "PEM H1\n(default)", "pem_h2": "PEM H2\n(extreme het.)",
        "pem_f035": "PEM $f$ = 0.35", "pem_f050": "PEM $f$ = 0.50", "B4_shift_late_c4": "Shift B4\n(late corr.)",
        "wind_clean": "Wind"}
LEV = ["anchor_off", "full", "anchor_strong"]
LLAB = {"anchor_off": "No anchor", "full": "Default anchor (1.0→0.3)", "anchor_strong": "Strong anchor (3.0→1.0)"}
LCOL = {"anchor_off": "#D55E00", "full": "#0072B2", "anchor_strong": "#009E73"}
LMARK = {"anchor_off": "s", "full": "o", "anchor_strong": "^"}


def src(scn, lev, seed):
    """Run directory and trajectory file (default-anchor runs from gate_components / operating_shift)."""
    if lev == "full" and scn in ("pem_clean", "pem_f035", "pem_f050", "wind_clean"):
        d = os.path.join(REV, "gate_components", "runs", scn, "full", f"seed_{seed:03d}")
        return d, os.path.join(REV, "physics_forgetting", "data", f"{scn}__full__seed_{seed:03d}.csv")
    if lev == "full" and scn == "B4_shift_late_c4":
        d = os.path.join(REV, "operating_shift", "runs", scn, "full", f"seed_{seed:03d}")
        return d, os.path.join(d, "trajectory.csv")
    d = os.path.join(HERE, "runs", scn, lev, f"seed_{seed:03d}")
    return d, os.path.join(d, "trajectory.csv")


def flat(b):
    b = b["body"] if isinstance(b, dict) and "body" in b else b
    return torch.cat([v.detach().float().cpu().ravel() for v in b.values()])


def drift(d):
    rec = pd.read_json(os.path.join(d, "rounds.jsonl"), lines=True).sort_values("round")
    th = {r: flat(torch.load(os.path.join(d, "candidates", f"round_{r:02d}.pt"), weights_only=False, map_location="cpu"))
          for r in range(0, len(rec) + 1)}
    n0 = float(th[0].norm())
    rows, t_prev = [], 0
    for _, x in rec.iterrows():
        r = int(x["round"])
        t_new = r if bool(x["accept"]) else t_prev
        rows.append(dict(round=r, accepted=bool(x["accept"]),
                         cand_drift=float((th[r] - th[0]).norm()) / n0,            # candidate vs warm start
                         trusted_drift=float((th[t_new] - th[0]).norm()) / n0,     # accepted model vs warm start
                         cand_step=float((th[r] - th[t_prev]).norm()) / float(th[t_prev].norm()),
                         accepted_step=float((th[t_new] - th[t_prev]).norm()) / float(th[t_prev].norm())))
        t_prev = t_new
    return pd.DataFrame(rows)


def forgetting_c1(d):
    f = os.path.join(d, "convergence_log.csv")
    if not os.path.exists(f):
        return np.nan
    c = pd.read_csv(f)
    c = c[c.client == 0].sort_values("round")
    return float(c.R2.max() - c.R2.iloc[-1])        # drop of warm-start client's R2 from its best


def pval(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.allclose(a - b, 0):
        return 1.0
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return 1.0


def main():
    rows, drs, trs = [], [], []
    for scn in SCN:
        for lev in LEV:
            for seed in range(10):
                d, tf = src(scn, lev, seed)
                if not os.path.exists(os.path.join(d, "DONE")):
                    continue
                ev, me = json.load(open(os.path.join(d, "eval.json"))), json.load(open(os.path.join(d, "meta.json")))
                dr = drift(d).assign(scenario=scn, level=lev, seed=seed)
                drs.append(dr)
                if os.path.exists(tf):
                    trs.append(pd.read_csv(tf).assign(scenario=scn, level=lev, seed=seed))
                r = dict(scenario=scn, level=lev, seed=seed, n_accepted=me["n_accepted"],
                         trusted_drift_final=dr.trusted_drift.iloc[-1], cand_drift_max=dr.cand_drift.max(),
                         cand_step_mean=dr.cand_step.mean(), accepted_step_mean=dr.accepted_step.mean(),
                         forgetting_client1=forgetting_c1(d))
                for b in ("best", "last"):
                    for k in ("R2", "PVR_P2", "PVR_P3", "NEW_R2"):
                        if k in ev[b]:
                            r[f"{b}_{k}"] = ev[b][k]
                rows.append(r)
    df, dr = pd.DataFrame(rows), pd.concat(drs)
    df.to_csv(os.path.join(OUT, "anchor_runs_long.csv"), index=False)
    dr.to_csv(os.path.join(OUT, "anchor_drift_long.csv"), index=False)
    if trs:
        pd.concat(trs).to_csv(os.path.join(OUT, "anchor_trajectories_long.csv"), index=False)

    mets = ["n_accepted", "best_R2", "last_R2", "best_PVR_P2", "last_PVR_P2", "best_NEW_R2", "last_NEW_R2",
            "trusted_drift_final", "cand_drift_max", "cand_step_mean", "accepted_step_mean", "forgetting_client1"]
    summ = df.groupby(["scenario", "level"])[[m for m in mets if m in df]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(os.path.join(OUT, "anchor_summary.csv"), index=False)
    tests = []
    for scn in SCN:
        base = df[(df.scenario == scn) & (df.level == "full")].set_index("seed")
        for lev in ("anchor_off", "anchor_strong"):
            x = df[(df.scenario == scn) & (df.level == lev)].set_index("seed")
            s = sorted(set(x.index) & set(base.index))
            for m in mets:
                if m not in df or x[m].isna().all():
                    continue
                tests.append(dict(scenario=scn, level=lev, metric=m, n=len(s), default_mean=base.loc[s, m].mean(),
                                  level_mean=x.loc[s, m].mean(), mean_diff=float((x.loc[s, m] - base.loc[s, m]).mean()),
                                  seeds_higher=int((x.loc[s, m] > base.loc[s, m]).sum()),
                                  seeds_lower=int((x.loc[s, m] < base.loc[s, m]).sum()), p=pval(x.loc[s, m], base.loc[s, m])))
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(OUT, "anchor_paired_tests.csv"), index=False)

    # figure: outcomes + drift per scenario (seed dots + mean bar)
    panels = [("best_R2", r"$R^2$ (deployed)"), ("last_PVR_P2", "PVR last trusted (indep.)"),
              ("trusted_drift_final", "Accepted-model drift\n(rel. to warm start)"), ("cand_step_mean", "Mean candidate step\n(relative)")]
    fig, axes = plt.subplots(len(panels), len(SCN), figsize=(PS.FIG_WIDE * 1.35, 7.4), constrained_layout=True)
    for j, scn in enumerate(SCN):
        for i, (m, yl) in enumerate(panels):
            ax = axes[i, j]
            for xi, lev in enumerate(LEV):
                v = df[(df.scenario == scn) & (df.level == lev)][m].dropna()
                if len(v):
                    jit = (np.arange(len(v)) - (len(v) - 1) / 2) * 0.05
                    ax.scatter(xi + jit, v, s=5, color=LCOL[lev], alpha=0.45, linewidths=0)
                    ax.plot([xi - 0.3, xi + 0.3], [v.mean()] * 2, color=LCOL[lev], linewidth=1.8)
            ax.set_xticks(range(3)); ax.set_xticklabels(["Off", "Default", "Strong"] if i == len(panels) - 1 else [], fontsize=6.5, rotation=45, ha="right")
            PS.style_axis(ax)
            if j == 0:
                ax.set_ylabel(yl, fontsize=7.5)
        axes[0, j].set_title(SLAB[scn], fontsize=8)
    PS.save_figure(fig, OUT, "fig_anchor_outcomes")

    # figure: drift trajectories (candidate dashed, accepted solid)
    sel = ["pem_h0", "pem_clean", "pem_h2", "B4_shift_late_c4", "wind_clean"]
    fig, axes = plt.subplots(1, len(sel), figsize=(PS.FIG_WIDE * 1.2, 2.4), constrained_layout=True)
    for j, scn in enumerate(sel):
        for lev in LEV:
            g = dr[(dr.scenario == scn) & (dr.level == lev)].groupby("round")
            if not len(g):
                continue
            axes[j].plot(g.cand_drift.mean().index, g.cand_drift.mean(), color=LCOL[lev], linestyle="--", linewidth=1.0)
            axes[j].plot(g.trusted_drift.mean().index, g.trusted_drift.mean(), color=LCOL[lev], linewidth=1.5,
                         marker=LMARK[lev], markevery=4, markersize=3.5, label=LLAB[lev])
        axes[j].set_title(SLAB[scn].replace("\n", " "), fontsize=8)
        axes[j].set_xlabel("Round"); axes[j].set_ylim(bottom=0); PS.style_axis(axes[j])
    axes[0].set_ylabel("Drift from warm start\n(relative L2)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h + [plt.Line2D([], [], color="0.4", linestyle="--")], l + ["Candidate (dashed)"], frameon=False,
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    PS.save_figure(fig, OUT, "fig_anchor_drift_trajectories")



if __name__ == "__main__":
    main()
