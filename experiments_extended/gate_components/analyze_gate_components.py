"""
Gate-component analysis: summary tables, paired tests, gate-decision breakdown,
per-round candidate trajectories, agreement with the main PI-SDFL results, figures.

Outputs (outputs/):
  gate_components_runs_long.csv     one row per run x body (best = deployed / last accepted)
  gate_components_summary.csv       scenario x variant x body: mean, SD of R2 and PVR (P0, P2, P3)
  gate_components_paired_tests.csv  full gate vs other variants (Wilcoxon, paired by seed)
  gate_components_breakdown.csv     reasons for rejection per scenario x variant
  gate_components_trajectories.csv  per-round candidate R2 and PVR (gate probe), mean over seeds
  gate_components_agreement.csv     full-gate runs vs the main results in results/
  fig_gate_components_pvr_independent.png, fig_gate_components_trajectories.png
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("GATE_RUNS", os.path.join(HERE, "runs"))
OUT = os.environ.get("GATE_OUT", os.path.join(HERE, "outputs"))
os.makedirs(OUT, exist_ok=True)
VARS = ["full", "acc_only", "phys_only", "always_accept"]
VLABEL = {"full": "Full gate", "acc_only": "Accuracy-only", "phys_only": "Physics-only",
          "always_accept": "No gate"}
SCN = ["pem_clean", "pem_f025", "pem_f035", "pem_f050", "wind_clean", "nlr_clean"]
SLABEL = {"pem_clean": "PEM clean", "pem_f025": "PEM f=0.25", "pem_f035": "PEM f=0.35",
          "pem_f050": "PEM f=0.50", "wind_clean": "Wind clean", "nlr_clean": "NLR clean"}

# ------------------------------------------------------------------ collect
rows, rounds = [], []
for done in glob.glob(os.path.join(RUNS, "*", "*", "seed_*", "DONE")):
    d = os.path.dirname(done)
    meta = json.load(open(os.path.join(d, "meta.json")))
    ev = json.load(open(os.path.join(d, "eval.json")))
    for body in ("best", "last"):
        rows.append(dict(scenario=meta["scenario"], variant=meta["variant"], seed=meta["seed"],
                         body=body, n_accepted=meta["n_accepted"], **ev[body]))
    r = pd.read_json(os.path.join(d, "rounds.jsonl"), lines=True)
    r["scenario"], r["variant"], r["seed"] = meta["scenario"], meta["variant"], meta["seed"]
    rounds.append(r.drop(columns=["heads"]))
long = pd.DataFrame(rows)
rnd = pd.concat(rounds, ignore_index=True)
long.to_csv(os.path.join(OUT, "gate_components_runs_long.csv"), index=False)
METRICS = ["R2", "PVR_P0", "PVR_P2", "PVR_P3"]

# ------------------------------------------------------------------ summary
g = long.groupby(["scenario", "variant", "body"])
summ = g[METRICS + ["n_accepted"]].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ["n_seeds"] = g.size()
summ["seeds_zero_ctx_P2"] = g.apply(lambda x: int((x.units_viol_P2 == 0).sum()))
summ = summ.reset_index()
summ.to_csv(os.path.join(OUT, "gate_components_summary.csv"), index=False)

# ------------------------------------------------------------------ paired tests vs full
tests = []
for (s, b), h in long.groupby(["scenario", "body"]):
    for m in ["R2", "PVR_P2", "PVR_P3"]:
        piv = h.pivot(index="seed", columns="variant", values=m)
        if "full" not in piv:
            continue
        for v in VARS[1:]:
            if v not in piv:
                continue
            d = (piv["full"] - piv[v]).dropna()
            if len(d) < 5:
                continue
            p = 1.0 if np.allclose(d, 0) else stats.wilcoxon(d, zero_method="zsplit").pvalue
            tests.append(dict(scenario=s, body=b, metric=m, comparator=v, n=len(d),
                              full_mean=piv["full"].mean(), comp_mean=piv[v].mean(),
                              seeds_full_lower=int((d < 0).sum()), seeds_tied=int((d == 0).sum()),
                              wilcoxon_p=p))
tests = pd.DataFrame(tests)
tests.to_csv(os.path.join(OUT, "gate_components_paired_tests.csv"), index=False)

# ------------------------------------------------------------------ gate breakdown
rnd["phys_fail"] = ~(rnd.physics_ok.astype(bool) & rnd.magnitude_ok.astype(bool))
rnd["acc_fail"] = ~rnd.accuracy_ok.astype(bool)
gb = rnd.groupby(["scenario", "variant"]).agg(
    decisions=("accept", "size"), accepted=("accept", "sum"),
    acc_pass_phys_fail=("phys_fail", lambda x: int((x & ~rnd.loc[x.index, "acc_fail"]).sum())),
    phys_pass_acc_fail=("acc_fail", lambda x: int((x & ~rnd.loc[x.index, "phys_fail"]).sum())),
    both_fail=("acc_fail", lambda x: int((x & rnd.loc[x.index, "phys_fail"]).sum())),
).reset_index()
gb.to_csv(os.path.join(OUT, "gate_components_breakdown.csv"), index=False)

# ------------------------------------------------------------------ per-round trajectories
tr = (rnd.groupby(["scenario", "variant", "round"])
         .agg(cand_R2=("R2_macro", "mean"), cand_PVR=("mono_viol_rate_worst", "mean"),
              accept_rate=("accept", "mean")).reset_index())
tr.to_csv(os.path.join(OUT, "gate_components_trajectories.csv"), index=False)

# ------------------------------------------------------------------ agreement with the main results
MAIN = {"pem_clean": "results/pem/final/PI-SDFL-full",
         "pem_f025": "results/pem/severity_sweep/frac_025/PI-SDFL-full",
         "pem_f035": "results/pem/severity_sweep/frac_035/PI-SDFL-full",
         "pem_f050": "results/pem/severity_sweep/frac_050/PI-SDFL-full",
         "wind_clean": "results/wind/clean/PI-SDFL-full",
         "nlr_clean": "results/nlr/clean/PI-SDFL-full"}
PROJ = os.environ.get("PI_SDFL_ROOT", os.path.dirname(os.path.dirname(HERE)))
agr = []
for s, rel in MAIN.items():
    fm = glob.glob(os.path.join(PROJ, rel, "seed_*", "final_metrics.json"))
    e = long[(long.scenario == s) & (long.variant == "full") & (long.body == "best")]
    if not fm or e.empty:
        continue
    pp = pd.DataFrame([json.load(open(f)) for f in fm])
    for m_new, m_old in [("R2", "global_R2"), ("PVR_P0", "global_mono_viol_rate")]:
        a, b = e[m_new], pp[m_old]
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 else np.nan
        diff = a.mean() - b.mean()
        agr.append(dict(scenario=s, metric=m_new, n_gate=len(a), n_main=len(b), gate_mean=a.mean(),
                        main_mean=b.mean(), diff=diff, pooled_sd=sd,
                        PASS=bool(abs(diff) <= sd + 1e-12) if len(a) > 1 else None))
agr = pd.DataFrame(agr)
agr.to_csv(os.path.join(OUT, "gate_components_agreement.csv"), index=False)

# ------------------------------------------------------------------ figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"full": "#2a78d6", "acc_only": "#eb6834", "phys_only": "#1baf7a", "always_accept": "#eda100"}
MRK = {"full": "o", "acc_only": "s", "phys_only": "^", "always_accept": "D"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})

present = [s for s in SCN if s in set(long.scenario)]
if present:
    # Fig 1: PVR on independent contexts (P2), best vs last body, per scenario (own x-scale)
    fig, axes = plt.subplots(len(present), 1, figsize=(6.5, 1.15 * len(present) + 0.8), squeeze=False)
    for ax, s in zip(axes[:, 0], present):
        for j, v in enumerate(VARS):
            for k, b in enumerate(["best", "last"]):
                x = long[(long.scenario == s) & (long.variant == v) & (long.body == b)].PVR_P2
                if x.empty:
                    continue
                y = j + (0.18 if b == "last" else -0.18)
                lo, hi = (np.percentile(x, [2.5, 97.5]) if len(x) > 1 else (x.mean(), x.mean()))
                ax.plot([lo, hi], [y, y], color=COL[v], lw=2, solid_capstyle="round")
                ax.plot(x.mean(), y, MRK[v], ms=7, color=COL[v],
                        mfc=COL[v] if b == "best" else "white", mew=2)
        xmax = long[long.scenario == s].PVR_P2.max()
        ax.set_xlim(0, max(1.1 * xmax, 0.002))
        ax.set_yticks(range(len(VARS)), [VLABEL[v] for v in VARS])
        ax.set_ylim(-0.6, len(VARS) - 0.4)
        ax.invert_yaxis()
        ax.set_title(SLABEL[s], loc="left", fontsize=9, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[-1, 0].set_xlabel("PVR on independent held-out contexts (mean, 2.5–97.5% of seeds)")
    fig.text(0.01, 0.995, "Filled marker = best-R² body (deployed);  hollow = last accepted body",
             va="top", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(os.path.join(OUT, "fig_gate_components_pvr_independent.png"), dpi=200)
    plt.close(fig)

    # Fig 2: per-round candidate trajectories, two separate panels (no dual axis)
    ts = [s for s in ["pem_clean", "pem_f035", "wind_clean"] if s in present]
    if ts:
        fig, axes = plt.subplots(2, len(ts), figsize=(2.6 * len(ts) + 0.6, 4.6), squeeze=False, sharex=True)
        for c, s in enumerate(ts):
            for v in ["always_accept", "full"]:
                h = tr[(tr.scenario == s) & (tr.variant == v)]
                axes[0, c].plot(h["round"], h.cand_R2, color=COL[v], lw=2, marker=MRK[v], ms=4, label=VLABEL[v])
                axes[1, c].plot(h["round"], h.cand_PVR, color=COL[v], lw=2, marker=MRK[v], ms=4)
            axes[0, c].set_title(SLABEL[s], loc="left", fontsize=9, color=INK)
            axes[1, c].set_xlabel("Round")
            for a in axes[:, c]:
                a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
        axes[0, 0].set_ylabel("Candidate macro R² (audit)")
        axes[1, 0].set_ylabel("Candidate worst PVR (gate probe)")
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_gate_components_trajectories.png"), dpi=200)
        plt.close(fig)

