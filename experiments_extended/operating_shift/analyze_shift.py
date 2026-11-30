"""
Operating-shift analysis: summary table, paired tests, A-vs-B identity check (rounds 0-7)
and the trusted-model trajectory figure.

Outputs (outputs/): shift_runs_long.csv, shift_trajectories_long.csv, shift_identity_A_vs_B.csv,
shift_summary.csv, shift_paired_tests.csv, fig_shift_trajectories.png/.pdf
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import plot_style as PS  # noqa: E402
from plot_style import plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("SHIFT_RUNS", os.path.join(HERE, "runs"))
OUT = os.environ.get("SHIFT_OUT", os.path.join(HERE, "outputs"))
os.makedirs(OUT, exist_ok=True)
CONDS = ["A_shift", "B_shift_late", "C_shift_const", "B4_shift_late_c4", "C4_shift_const_c4"]
CLAB = {"A_shift": "A: shift only", "B_shift_late": "B: + corr. client 3, r ≥ 8",
        "C_shift_const": "C: + corr. client 3, all r", "B4_shift_late_c4": "B4: + corr. client 4, r ≥ 8",
        "C4_shift_const_c4": "C4: + corr. client 4, all r"}
VARS = ["full", "acc_only", "phys_only", "always_accept"]


def pval(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if len(d) < 2 or np.allclose(d, 0):
        return 1.0
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return 1.0


def load():
    rows, traj = [], []
    for f in sorted(glob.glob(os.path.join(RUNS, "*", "*", "seed_*", "DONE"))):
        d = os.path.dirname(f)
        ev, me = json.load(open(os.path.join(d, "eval.json"))), json.load(open(os.path.join(d, "meta.json")))
        t = pd.read_csv(os.path.join(d, "trajectory.csv"))
        traj.append(t)
        r = dict(condition=me["condition"], variant=me["variant"], seed=me["seed"], n_accepted=me["n_accepted"],
                 acc_clean_rounds=int(t[(t["round"] > 0) & (~t.corrupted_round)].accepted.sum()),
                 n_clean_rounds=int(((t["round"] > 0) & (~t.corrupted_round)).sum()),
                 acc_corrupt_rounds=int(t[t.corrupted_round].accepted.sum()),
                 n_corrupt_rounds=int(t.corrupted_round.sum()))
        for body in ("best", "last", "frozen"):
            for k in ("R2", "PVR_P2", "PVR_P3", "NEW_R2", "NEW_RMSE"):
                r[f"{body}_{k}"] = ev[body][k]
        rows.append(r)
    return pd.DataFrame(rows), (pd.concat(traj) if traj else pd.DataFrame())


def identity_check():
    """Candidate bodies of rounds 0-7 must be bit-identical between A and B (same variant, seed)."""
    res = []
    for cb, v in [(cb, v) for cb in ("B_shift_late", "B4_shift_late_c4") for v in VARS]:
        for da in sorted(glob.glob(os.path.join(RUNS, "A_shift", v, "seed_*"))):
            db = da.replace("A_shift", cb)
            if not (os.path.exists(os.path.join(da, "DONE")) and os.path.exists(os.path.join(db, "DONE"))):
                continue
            same = True
            for r in range(0, 8):
                a = torch.load(os.path.join(da, "candidates", f"round_{r:02d}.pt"), weights_only=False, map_location="cpu")
                b = torch.load(os.path.join(db, "candidates", f"round_{r:02d}.pt"), weights_only=False, map_location="cpu")
                a, b = (a["body"] if "body" in a else a), (b["body"] if "body" in b else b)
                same &= all(torch.equal(a[k], b[k]) for k in a)
            ra = pd.read_json(os.path.join(da, "rounds.jsonl"), lines=True).head(7)
            rb = pd.read_json(os.path.join(db, "rounds.jsonl"), lines=True).head(7)
            same &= list(ra.accept) == list(rb.accept)
            res.append(dict(condition=cb, variant=v, seed=int(da[-3:]), rounds_0_7_identical=bool(same)))
    return pd.DataFrame(res)


def main():
    df, tr = load()
    if df.empty:
        print("no runs found"); return
    df.to_csv(os.path.join(OUT, "shift_runs_long.csv"), index=False)
    tr.to_csv(os.path.join(OUT, "shift_trajectories_long.csv"), index=False)
    ide = identity_check()
    ide.to_csv(os.path.join(OUT, "shift_identity_A_vs_B.csv"), index=False)

    # summary
    summ = []
    for c in CONDS:
        for v in VARS:
            x = df[(df.condition == c) & (df.variant == v)].sort_values("seed")
            if x.empty:
                continue
            r = dict(condition=c, variant=v, n_seeds=len(x))
            for k in ["n_accepted", "acc_clean_rounds", "acc_corrupt_rounds", "best_R2", "last_R2", "best_PVR_P2",
                      "last_PVR_P2", "best_NEW_R2", "last_NEW_R2", "frozen_NEW_R2", "best_NEW_RMSE", "last_NEW_RMSE",
                      "frozen_NEW_RMSE", "frozen_R2", "frozen_PVR_P2"]:
                r[f"{k}_mean"], r[f"{k}_std"] = x[k].mean(), x[k].std(ddof=1)
            r["n_clean_rounds"], r["n_corrupt_rounds"] = int(x.n_clean_rounds.iloc[0]), int(x.n_corrupt_rounds.iloc[0])
            summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(OUT, "shift_summary.csv"), index=False)

    # paired tests
    tests = []
    for c in CONDS:
        base = df[(df.condition == c) & (df.variant == "full")].set_index("seed")
        for v in VARS:
            x = df[(df.condition == c) & (df.variant == v)].set_index("seed")
            s = sorted(set(x.index))
            for body in ("best", "last"):
                tests.append(dict(condition=c, variant=v, body=body, comparison="vs Frozen-Reference", metric="NEW_R2",
                                  n=len(s), mean_diff=float((x.loc[s, f"{body}_NEW_R2"] - x.loc[s, "frozen_NEW_R2"]).mean()),
                                  seeds_better=int((x.loc[s, f"{body}_NEW_R2"] > x.loc[s, "frozen_NEW_R2"]).sum()),
                                  p=pval(x.loc[s, f"{body}_NEW_R2"], x.loc[s, "frozen_NEW_R2"])))
                if v != "full":
                    s2 = sorted(set(s) & set(base.index))
                    for k in ("NEW_R2", "R2", "PVR_P2"):
                        tests.append(dict(condition=c, variant=v, body=body, comparison="vs Full gate", metric=k, n=len(s2),
                                          mean_diff=float((x.loc[s2, f"{body}_{k}"] - base.loc[s2, f"{body}_{k}"]).mean()),
                                          seeds_better=int((x.loc[s2, f"{body}_{k}"] > base.loc[s2, f"{body}_{k}"]).sum()),
                                          p=pval(x.loc[s2, f"{body}_{k}"], base.loc[s2, f"{body}_{k}"])))
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(OUT, "shift_paired_tests.csv"), index=False)

    # figure: trusted-model trajectories (new-region R2, independent PVR), Frozen-Reference dashed
    fig, axes = plt.subplots(2, 5, figsize=(PS.FIG_WIDE * 1.45, 4.8), constrained_layout=True)
    for j, c in enumerate(CONDS):
        t = tr[tr.condition == c]
        for v in VARS:
            g = t[t.variant == v].groupby("round")
            if not len(g):
                continue
            for i, k in enumerate(["NEW_R2", "PVR_P2"]):
                axes[i, j].plot(g[f"trusted_{k}"].mean().index, g[f"trusted_{k}"].mean(), color=PS.VCOL[v], linewidth=1.4,
                                marker=PS.VMARK[v], markevery=4, markersize=4, label=PS.VLAB[v])
        fz = t[t["round"] == 0]
        for i, k in enumerate(["NEW_R2", "PVR_P2"]):
            if len(fz):
                axes[i, j].axhline(fz[f"cand_{k}"].mean(), color=PS.VCOL["frozen"], linestyle="--", linewidth=1.0,
                                   label=PS.VLAB["frozen"])
            if c.startswith("B"):
                axes[i, j].axvline(7.5, color="0.6", linestyle=":", linewidth=0.9)
        axes[0, j].set_title(CLAB[c], fontsize=8, pad=14)
    for ax in axes.ravel():
        ax.set_xlim(-0.5, 20.5); ax.set_xticks([0, 5, 10, 15, 20]); PS.style_axis(ax)
    for ax in axes[1]:
        ax.set_xlabel("Round (0 = warm start)"); ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel(r"$R^2$, new region (120–150 A)")
    axes[1, 0].set_ylabel("PVR (independent probe)")
    for ax, l in zip(axes.ravel(), "abcdefghij"):
        PS.panel_label(ax, f"({l})")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    PS.save_figure(fig, OUT, "fig_shift_trajectories")



if __name__ == "__main__":
    main()
