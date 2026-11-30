"""
Order / warm-start / ring-size / participation analysis vs the default configuration
(gate_components and operating_shift runs; order_core reproduces them exactly), communication
estimate and measured compute time, figures.

Outputs (outputs/): order_scale_runs_long.csv, order_scale_paired_tests_vs_default.csv,
order_scale_order_sensitivity.csv, order_scale_gate_value_per_config.csv, order_scale_summary.csv,
order_scale_communication.csv, fig_order_scale_order, fig_order_scale_warmstart,
fig_order_scale_scale_participation
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REV, "common"))
sys.path.insert(0, HERE)
import plot_style as PS  # noqa: E402
from plot_style import plt  # noqa: E402
import order_core as OC  # noqa: E402

OUT = os.environ.get("ORDER_SCALE_OUT", os.path.join(HERE, "outputs"))
os.makedirs(OUT, exist_ok=True)
REF = {"pem_f050": ("gate_components", "pem_f050"), "pem_clean": ("gate_components", "pem_clean"), "wind_clean": ("gate_components", "wind_clean"),
       "nlr_clean": ("gate_components", "nlr_clean"), "B4": ("operating_shift", "B4_shift_late_c4"), "B": ("operating_shift", "B_shift_late")}
BLAB = {"pem_f050": "PEM, $f$ = 0.50 (client 4 corrupted)", "B4": "Shift B4 (client 4 corrupted, r ≥ 8)",
        "B": "Shift B (client 3 corrupted, r ≥ 8)", "wind_clean": "Wind", "nlr_clean": "NLR", "pem_clean": "PEM, clean"}
METRICS = ["n_accepted", "acc_corrupt", "best_R2", "best_PVR_P2", "last_R2", "last_PVR_P2", "best_NEW_R2", "last_NEW_R2",
           "best_round"]


def pval(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.allclose(a - b, 0):
        return 1.0
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return 1.0


def run_row(d, config, spec, variant, seed, base):
    ev = json.load(open(os.path.join(d, "eval.json")))
    rj = pd.read_json(os.path.join(d, "rounds.jsonl"), lines=True)
    acc = rj.accept.astype(bool)
    imp = acc & (rj.R2_macro > rj.r2_best)
    start = OC.BASES[base][3]
    r = dict(config=config, part=spec["part"], base=base, order=OC.oname(spec["order"]), K=spec["K"], p=spec["p"],
             variant=variant, seed=seed, n_accepted=int(acc.sum()),
             acc_corrupt=int(acc[rj["round"] >= start].sum()) if start else np.nan,
             best_round=int(rj["round"][imp].max()) if imp.any() else 0)
    for b in ("best", "last"):
        for k in ("R2", "PVR_P2", "NEW_R2"):
            r[f"{b}_{k}"] = ev[b].get(k, np.nan)
    mp = os.path.join(d, "meta.json")
    if os.path.exists(mp):
        m = json.load(open(mp))
        for k in ("time_train_s", "time_gate_s", "body_params", "runtime_s"):
            r[k] = m.get(k, np.nan)
    return r


def load():
    rows = []
    for name, spec in OC.CONFIGS.items():
        if spec["part"] == "V":
            continue
        for v in spec["variants"]:
            for f in glob.glob(os.path.join(HERE, "runs", name, v, "seed_*", "DONE")):
                d = os.path.dirname(f)
                rows.append(run_row(d, name, spec, v, int(d[-3:]), spec["base"]))
    default = dict(part="default", order=(0, 1, 2, 3), K=4, p=1.0)
    for base, (exp, scn) in REF.items():
        for v in ("full", "acc_only"):
            for f in glob.glob(os.path.join(REV, exp, "runs", scn, v, "seed_*", "DONE")):
                d = os.path.dirname(f)
                rows.append(run_row(d, "default", default, v, int(d[-3:]), base))
    return pd.DataFrame(rows)


def cfglabel(r):
    if r.part in ("default", "A", "B"):
        return "-".join(r.order[1:])
    return f"K = {r.K}" if r.part == "C" else f"p = {r.p:.2f}"


def main():
    df = load()
    if df.empty:
        print("no runs"); return
    df["label"] = df.apply(cfglabel, axis=1)
    df.to_csv(os.path.join(OUT, "order_scale_runs_long.csv"), index=False)

    # paired tests vs the default configuration (same base, variant, seed)
    tests = []
    for (base, v), g in df.groupby(["base", "variant"]):
        ref = g[g.part == "default"].set_index("seed")
        if ref.empty:
            continue
        for cfg, x in g[g.part != "default"].groupby("config"):
            x = x.set_index("seed")
            s = sorted(set(x.index) & set(ref.index))
            for k in METRICS:
                if x[k].isna().all():
                    continue
                tests.append(dict(base=base, variant=v, config=cfg, part=x.part.iloc[0], label=x.label.iloc[0], metric=k,
                                  n=len(s), default_mean=ref.loc[s, k].mean(), config_mean=x.loc[s, k].mean(),
                                  mean_diff=float((x.loc[s, k] - ref.loc[s, k]).mean()), p=pval(x.loc[s, k], ref.loc[s, k])))
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(OUT, "order_scale_paired_tests_vs_default.csv"), index=False)

    # order sensitivity (Part A + default): Friedman across orders, spread of means
    sens = []
    for (base, v), g in df[df.part.isin(["default", "A"])].groupby(["base", "variant"]):
        piv_all = {}
        for k in ["best_R2", "last_PVR_P2", "best_PVR_P2", "last_R2", "last_NEW_R2", "n_accepted", "acc_corrupt"]:
            if g[k].isna().all():
                continue
            piv = g.pivot_table(index="seed", columns="label", values=k).dropna()
            piv_all[k] = piv
            p = np.nan
            if piv.shape[1] >= 3 and len(piv) >= 3 and not np.allclose(piv.values, piv.values[:, :1]):
                try:
                    p = float(friedmanchisquare(*[piv[c] for c in piv.columns]).pvalue)
                except ValueError:
                    pass
            sens.append(dict(base=base, variant=v, metric=k, n_orders=piv.shape[1], n_seeds=len(piv),
                             min_mean=piv.mean().min(), max_mean=piv.mean().max(), spread=piv.mean().max() - piv.mean().min(),
                             worst_order=piv.mean().idxmax() if "PVR" in k else piv.mean().idxmin(), friedman_p=p))
    sens = pd.DataFrame(sens)
    sens.to_csv(os.path.join(OUT, "order_scale_order_sensitivity.csv"), index=False)

    # gate value per configuration (full vs acc_only)
    gv = []
    for (base, cfg), g in df.groupby(["base", "config"]):
        f, a = g[g.variant == "full"].set_index("seed"), g[g.variant == "acc_only"].set_index("seed")
        s = sorted(set(f.index) & set(a.index))
        if len(s) < 2:
            continue
        for k in ["last_PVR_P2", "best_PVR_P2", "last_NEW_R2", "best_R2", "acc_corrupt"]:
            if f[k].isna().all():
                continue
            gv.append(dict(base=base, config=cfg, label=g.label.iloc[0], part=g.part.iloc[0], metric=k, n=len(s),
                           full=f.loc[s, k].mean(), acc_only=a.loc[s, k].mean(),
                           diff_full_minus_acc=float((f.loc[s, k] - a.loc[s, k]).mean()), p=pval(f.loc[s, k], a.loc[s, k])))
    gv = pd.DataFrame(gv)
    gv.to_csv(os.path.join(OUT, "order_scale_gate_value_per_config.csv"), index=False)

    # summary
    summ = df.groupby(["part", "base", "config", "label", "variant"])[METRICS].agg(["mean", "std", "count"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(os.path.join(OUT, "order_scale_summary.csv"), index=False)

    # communication (estimated) + measured compute
    comm = []
    for ds, base in [("pem", "pem_clean"), ("wind", "wind_clean"), ("nlr", "nlr_clean")]:
        x = df[(df.base == base) & df.body_params.notna()]
        if x.empty:
            continue
        P = int(x.body_params.iloc[0]); B = 4 * P
        for K in sorted(set(x.K.astype(int))):
            y = x[x.K == K]
            comm.append(dict(dataset=ds, K=K, body_params=P, body_kB=B / 1024,
                             ring_body_transfers=K, ring_kB=K * B / 1024,
                             gate_extra_lap_kB=(K - 1) * B / 1024 + 3 * K * 4 / 1024, gate_piggyback_scalars=3 * K,
                             gate_piggyback_kB=3 * K * 4 / 1024, fedavg_kB=2 * K * B / 1024,
                             measured_train_s_per_round=y.time_train_s.mean() / 20,
                             measured_gate_s_per_round=y.time_gate_s.mean() / 20))
    comm = pd.DataFrame(comm)
    comm.to_csv(os.path.join(OUT, "order_scale_communication.csv"), index=False)

    # ------------------------------------------------------------- figures
    def panel(ax, g, k, order_labels):
        for xi, lab in enumerate(order_labels):
            for v, off in (("full", -0.15), ("acc_only", 0.15)):
                y = g[(g.label == lab) & (g.variant == v)][k].dropna()
                if len(y):
                    jit = (np.arange(len(y)) - (len(y) - 1) / 2) * 0.025
                    ax.scatter(xi + off + jit, y, s=5, color=PS.VCOL[v], alpha=0.45, linewidths=0)
                    ax.plot([xi + off - 0.12, xi + off + 0.12], [y.mean()] * 2, color=PS.VCOL[v], linewidth=1.8,
                            label=PS.VLAB[v] if xi == 0 else None)
        ax.set_xticks(range(len(order_labels)))
        PS.style_axis(ax)

    # Fig A: order
    bases = [b for b in ["pem_f050", "B4", "B", "wind_clean", "nlr_clean"] if b in set(df[df.part == "A"].base)]
    if bases:
        mets = [("last_PVR_P2", "PVR last trusted\n(indep. probe)"), ("best_R2", r"$R^2$ deployed"),
                ("last_NEW_R2", r"$R^2$ new region, last")]
        fig, axes = plt.subplots(3, len(bases), figsize=(PS.FIG_WIDE * 1.3, 6.0), constrained_layout=True, squeeze=False)
        for j, b in enumerate(bases):
            g = df[(df.base == b) & df.part.isin(["default", "A"])]
            labs = ["1-2-3-4"] + sorted(set(g.label) - {"1-2-3-4"})
            for i, (k, yl) in enumerate(mets):
                ax = axes[i, j]
                if g[k].isna().all():
                    ax.axis("off"); continue
                panel(ax, g, k, labs)
                ax.set_xticklabels(labs if i == 2 or g["last_NEW_R2"].isna().all() and i == 1 else [],
                                   rotation=55, ha="right", fontsize=6.5)
                if j == 0 or i == 2:
                    ax.set_ylabel(yl, fontsize=7.5)
            axes[0, j].set_title(BLAB[b], fontsize=7.5)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
        PS.save_figure(fig, OUT, "fig_order_scale_order")

    # Fig B: warm-start rotations
    bb = [b for b in ["pem_clean", "pem_f050", "wind_clean", "nlr_clean"] if b in set(df[df.part == "B"].base)]
    if bb:
        fig, axes = plt.subplots(2, len(bb), figsize=(PS.FIG_WIDE, 3.8), constrained_layout=True, squeeze=False)
        for j, b in enumerate(bb):
            g = df[(df.base == b) & df.part.isin(["default", "B"]) & (df.variant == "full")].copy()
            g["label"] = g.order.str[1]
            labs = sorted(set(g.label))
            for i, (k, yl) in enumerate([("best_R2", r"$R^2$ deployed"), ("last_PVR_P2", "PVR last trusted")]):
                panel(axes[i, j], g, k, labs)
                axes[i, j].set_xticklabels([f"Client {l}" for l in labs] if i == 1 else [], rotation=30, ha="right")
                if j == 0:
                    axes[i, j].set_ylabel(yl)
            axes[0, j].set_title(BLAB[b], fontsize=7.5)
        fig.supxlabel("Warm-start client (same cyclic ring)", fontsize=8)
        PS.save_figure(fig, OUT, "fig_order_scale_warmstart")

    # Fig C/D: scale and participation
    cb = [b for b in ["pem_clean", "pem_f050", "wind_clean"] if b in set(df[df.part.isin(["C", "D"])].base)]
    if cb:
        fig, axes = plt.subplots(2, 2 * len(cb), figsize=(PS.FIG_WIDE * 1.3, 4.0), constrained_layout=True, squeeze=False)
        for j, b in enumerate(cb):
            for t, part, labs in ((0, "C", ["K = 4", "K = 8", "K = 16"]), (1, "D", ["p = 1.00", "p = 0.75", "p = 0.50"])):
                g = df[(df.base == b) & df.part.isin(["default", part])].copy()
                g.loc[g.part == "default", "label"] = labs[0]
                for i, (k, yl) in enumerate([("best_R2", r"$R^2$ deployed"), ("last_PVR_P2", "PVR last trusted")]):
                    ax = axes[i, 2 * j + t]
                    panel(ax, g, k, labs)
                    ax.set_xticklabels(labs if i == 1 else [], rotation=30, ha="right", fontsize=6.5)
                    if 2 * j + t == 0:
                        ax.set_ylabel(yl)
                axes[0, 2 * j + t].set_title(f"{BLAB[b].split(' (')[0]}\n{'ring size' if part == 'C' else 'participation'}", fontsize=7)
        h, l = axes[0, 2].get_legend_handles_labels() if len(cb) > 1 else axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
        PS.save_figure(fig, OUT, "fig_order_scale_scale_participation")



if __name__ == "__main__":
    main()
