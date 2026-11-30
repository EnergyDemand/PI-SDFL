"""
Anchor regularization under heterogeneity and corruption: parameter drift and outcomes.

Anchor levels (only the anchor settings change; full gate and everything else as default):
  full           default anchor, mu 1.0 -> 0.3 (linear over rounds)
  anchor_off     use_anchor = False (as in the no-anchor ablation)
  anchor_strong  mu 3.0 -> 1.0
Scenarios:
  pem_h0      homogeneous PEM: all 4 clients sample the same full envelope (15-150 A,
              40-78 C, 1-7 bar); per-client n and noise as in the default benchmark;
              generator seeds 401-404.
  pem_clean   default PEM benchmark (H1, default heterogeneity)
  pem_h2      extreme heterogeneity (stress test, not typical operation): non-overlapping
              current bands per client, 15-50 / 50-85 / 85-120 / 120-150 A; T/P ranges, n and
              noise as in the default benchmark; generator seeds 501-504.
  pem_f035, pem_f050   current-component corruption of client 4
  B4_shift_late_c4     operating shift + corruption of client 4 from round 8 (operating_shift/)
  wind_clean
Test sets and probes are identical across anchor levels: global PEM test set, the
independent probes P2/P3, and the new-region test set for B4.
The anchor levels are registered in gate_core.VARIANTS and pem_h0 / pem_h2 are added by
wrapping gate_core.load_scenario (in memory; no file is modified).
After training, every saved body (round 0 + 20 candidates) is evaluated (trajectory.csv).

Usage: python anchor_core.py <scenario> <anchor_level> <seed>
"""
import dataclasses
import importlib
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REV, "gate_components"))
sys.path.insert(0, os.path.join(REV, "operating_shift"))
import gate_core as GC  # noqa: E402
import shift_core as SC  # noqa: E402

RUNS_ROOT = os.path.join(HERE, "runs")
LEVELS = {"full": dict(), "anchor_off": dict(use_anchor=False),
          "anchor_strong": dict(mu_anchor_start=3.0, mu_anchor_floor=1.0)}
GC.VARIANTS.update({k: v for k, v in LEVELS.items() if k != "full"})
SCENARIOS = ["pem_h0", "pem_clean", "pem_h2", "pem_f035", "pem_f050", "B4_shift_late_c4", "wind_clean"]
# default client definitions (n, T, P, noise) from generate_controlled_pem.py
DEFAULT_SITES = [dict(n=2000, I_lo=30, I_hi=150, T_lo=50, T_hi=75, P_lo=2, P_hi=6, noise=0.020),
               dict(n=900, I_lo=25, I_hi=130, T_lo=45, T_hi=72, P_lo=2, P_hi=7, noise=0.035),
               dict(n=600, I_lo=20, I_hi=140, T_lo=40, T_hi=78, P_lo=1, P_hi=6, noise=0.050),
               dict(n=500, I_lo=15, I_hi=120, T_lo=40, T_hi=70, P_lo=1, P_hi=5, noise=0.070)]
H2_BANDS = [(15, 50), (50, 85), (85, 120), (120, 150)]


def site_specs(level):
    out = []
    for i, s in enumerate(DEFAULT_SITES):
        s = dict(s)
        if level == "pem_h0":
            s.update(I_lo=15, I_hi=150, T_lo=40, T_hi=78, P_lo=1, P_hi=7, seed=401 + i)
        else:
            s.update(I_lo=H2_BANDS[i][0], I_hi=H2_BANDS[i][1], seed=501 + i)
        out.append(s)
    return out


_orig_load = GC.load_scenario
GC.SCENARIOS.update({"pem_h0": ("pem", dict()), "pem_h2": ("pem", dict())})


def load_scenario(scenario, U, R, C, cfg):
    if scenario not in ("pem_h0", "pem_h2"):
        return _orig_load(scenario, U, R, C, cfg)
    splits, std, Xe, ye, Ie, Ip, xp, diag = _orig_load("pem_clean", U, R, C, cfg)
    sys.path.insert(0, os.path.join(GC.PROJECT, "src_elect"))
    G = importlib.import_module("generate_controlled_pem")
    new = []
    for i, s in enumerate(site_specs(scenario)):
        df = G.generate_site(**s)
        X = df[C.FEATURES].values.astype(np.float32)
        y = df[C.TARGET].values.astype(np.float32)
        new.append(U.ClientSplit(X, y, std, cfg, seed=0 + i))   # same split convention as load_data
    diag = dict(diag, heterogeneity=scenario, sites=site_specs(scenario),
                label="extreme heterogeneity (stress test)" if scenario == "pem_h2" else "homogeneous")
    return new, std, Xe, ye, Ie, Ip, xp, diag


GC.load_scenario = load_scenario


def run_dir(scenario, level, seed, root=RUNS_ROOT):
    return os.path.join(root, scenario, level, f"seed_{seed:03d}")


def trajectory(scenario, level, seed, rd):
    """Evaluate round-0 + 20 candidate bodies (pooled-head test R2 + independent probes)."""
    out = os.path.join(rd, "trajectory.csv")
    if os.path.exists(out):
        return
    ds = GC.SCENARIOS[scenario][0]
    U, R, C = GC.import_dataset(ds)
    cfg = dataclasses.replace(U.make_config("final"), seeds=(seed,), **GC.VARIANTS[level])
    splits, std, Xe, ye, Ie, Ip, xp, _ = GC.load_scenario(scenario, U, R, C, cfg)
    rec = pd.read_json(os.path.join(rd, "rounds.jsonl"), lines=True).set_index("round")
    ev = {}
    for r in range(cfg.rounds + 1):
        b = torch.load(os.path.join(rd, "candidates", f"round_{r:02d}.pt"), map_location=U.DEVICE, weights_only=False)
        b = b["body"] if isinstance(b, dict) and "body" in b else b
        ev[r] = GC.eval_body(ds, U, C, b, splits, std, cfg, seed, Xe, ye, Ie, Ip, xp)
    rows, trusted = [], 0
    for r in range(cfg.rounds + 1):
        acc = bool(rec.loc[r, "accept"]) if r > 0 else True
        trusted = r if (r > 0 and acc) else trusted
        row = dict(scenario=scenario, variant=level, seed=seed, round=r, accepted=acc, trusted_from=trusted)
        for k in ("R2", "PVR_P0", "PVR_P2", "PVR_P3"):
            row[f"cand_{k}"], row[f"trusted_{k}"] = ev[r][k], ev[trusted][k]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False)


def run_one(scenario, level, seed, root=RUNS_ROOT):
    if scenario.startswith("B4"):
        rd = SC.run_one(scenario, level, seed, root)          # shift_core; anchor level via GC.VARIANTS
    else:
        rd = GC.run_one(scenario, level, seed, root)
        trajectory(scenario, level, seed, rd)
    # anchor-setting check: logged mu per round must match the requested level
    rl = pd.read_csv(os.path.join(rd, "round_log.csv"))
    mu = rl["mu_anchor"].to_numpy(float)
    cfgl = {**dict(use_anchor=True, mu_anchor_start=1.0, mu_anchor_floor=0.3), **LEVELS[level]}
    if not cfgl["use_anchor"]:
        exp = np.zeros(len(mu))
    else:
        frac = np.arange(len(mu)) / max(len(mu) - 1, 1)
        exp = cfgl["mu_anchor_floor"] + (cfgl["mu_anchor_start"] - cfgl["mu_anchor_floor"]) * (1 - frac)
    if not np.allclose(mu, exp, atol=1e-9):
        os.remove(os.path.join(rd, "DONE"))
        raise RuntimeError(f"anchor schedule mismatch: {mu} vs {exp}")
    open(os.path.join(rd, "ANCHOR_OK"), "w").write(f"{level}: mu {mu[0]:.3f} -> {mu[-1]:.3f}\n")
    print(f"anchor check OK {scenario}/{level}/{seed}: mu {mu[0]:.2f} -> {mu[-1]:.2f}")
    return rd


if __name__ == "__main__":
    run_one(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else RUNS_ROOT)
