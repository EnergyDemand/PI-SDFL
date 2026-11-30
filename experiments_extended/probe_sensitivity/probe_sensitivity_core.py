"""
Gate-probe sensitivity: size and sampling design of the probe used by the trust gate.

Only the gate probe changes. The monotonicity-training probe (L_mono) stays the default
probe: C.score_candidate calls get I_probe_phys / x_probe_norm replaced, while every
C.train_local call is checked to still receive the default probe objects (a run fails
if not). Everything else is the PI-SDFL training loop, run through gate_core.py
(scenario loading, round recorder, evaluation on the independent held-out probes).

Gate-probe designs (built only from TRAINING partitions; never from test data):
  quantile_N : N/50 contexts (each non-physics feature at quantile (k+0.5)/K of pooled
               training data) x 50 evenly spaced physics values
  random_N   : N points; context = random pooled training row, physics value ~ U[lo, hi]
  lhs_N      : N-point Latin hypercube over [lo, hi] x (1st-99th pct box of each feature)
  local_250  : quantile design from the warm-start client's training data only, physics
               range = that client's 1st-99th pct (no pooled data needed)
  orig       : the default probe objects (identity check)
  N in {50, 250, 1000}; [lo, hi] = range of the default probe. Random and LHS probes are
  re-drawn per training seed (probe seed = 7000 + seed).

Usage: python probe_sensitivity_core.py <scenario> <config> <seed> [root]
"""
import dataclasses
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gate_components"))
import gate_core as GC  # noqa: E402

RUNS_ROOT = os.path.join(HERE, "runs")
SIZES = [50, 250, 1000]
CONFIGS = [f"{d}_{n}" for d in ("quantile", "random", "lhs") for n in SIZES] + ["local_250"]
SCENARIOS = ["pem_f035", "pem_f050", "wind_clean"]
M_SWEEP = 50


def build_gate_probe(ds, splits, std, I_orig, x_orig, config, seed):
    """Return (I_probe tensor, x_probe tensor, info dict) shaped like the originals."""
    dev = x_orig.device
    if config == "orig":
        return I_orig, x_orig, dict(config="orig", n_points=int(x_orig.shape[0]))
    design, n = config.rsplit("_", 1)
    n = int(n)
    VM, VS, _, _ = GC._phys_consts(ds, std)
    I0 = I_orig.detach().cpu().numpy().ravel()
    pool = splits[0].X_train if design == "local" else np.concatenate([s.X_train for s in splits])
    pool = np.asarray(pool, np.float64)
    if design == "local":
        lo, hi = np.percentile(np.asarray(splits[0].I_train, np.float64), [1, 99])
    else:
        lo, hi = float(I0.min()), float(I0.max())
    d = pool.shape[1]
    rng = np.random.default_rng(7000 + seed)
    if design in ("quantile", "local"):
        K = max(n // M_SWEEP, 1)
        q = (np.arange(K) + 0.5) / K
        ctx = np.quantile(pool, q, axis=0)                  # [K, d]
        V = np.tile(np.linspace(lo, hi, M_SWEEP), K)
        X = np.repeat(ctx, M_SWEEP, axis=0)
    elif design == "random":
        X = pool[rng.integers(0, len(pool), n)].copy()
        V = rng.uniform(lo, hi, n)
    elif design == "lhs":
        u = qmc.LatinHypercube(d=d, seed=7000 + seed).random(n)
        p1, p99 = np.percentile(pool, [1, 99], axis=0)
        X = p1 + u * (p99 - p1)
        V = lo + u[:, 0] * (hi - lo)
    else:
        raise ValueError(config)
    X[:, 0] = (V - VM) / VS
    I_t = torch.tensor(V, dtype=I_orig.dtype, device=dev).reshape((-1,) + tuple(I_orig.shape[1:]))
    x_t = torch.tensor(X, dtype=x_orig.dtype, device=dev)
    info = dict(config=config, design=design, n_points=int(len(V)), phys_lo=float(lo),
                phys_hi=float(hi), probe_seed=7000 + seed,
                source="warm-start client training data" if design == "local" else "pooled training data")
    return I_t, x_t, info


def validate_probe(ds, std, I_t, x_t, I_orig, x_orig):
    """Structural checks; raises AssertionError on failure."""
    VM, VS, _, _ = GC._phys_consts(ds, std)
    I0 = I_orig.detach().cpu().numpy().ravel()
    X0 = x_orig.detach().cpu().numpy()
    # convention used here: column 0 of x is the standardized physics variable
    assert np.allclose(X0[:, 0], (I0 - VM) / VS, atol=1e-4), "original probe col-0 convention mismatch"
    I = I_t.detach().cpu().numpy().ravel()
    X = x_t.detach().cpu().numpy()
    assert X.shape[1] == X0.shape[1] and X.shape[0] == I.shape[0], "shape mismatch"
    assert np.isfinite(X).all() and np.isfinite(I).all(), "non-finite probe"
    assert np.allclose(X[:, 0], (I - VM) / VS, atol=1e-4), "col-0 not consistent with physics value"
    assert I_t.dtype == I_orig.dtype and x_t.dtype == x_orig.dtype and I_t.device == I_orig.device


def run_dir(scenario, config, seed, root=RUNS_ROOT):
    return os.path.join(root, scenario, config, f"seed_{seed:03d}")


def run_one(scenario, config, seed, root=RUNS_ROOT, cfg_overrides=None):
    ds = GC.SCENARIOS[scenario][0]
    rd = run_dir(scenario, config, seed, root)
    if os.path.exists(os.path.join(rd, "DONE")):
        print(f"skip (done): {rd}")
        return rd
    os.makedirs(rd, exist_ok=True)
    U, R, C = GC.import_dataset(ds)
    cfg = dataclasses.replace(U.make_config("final"), seeds=(seed,), **(cfg_overrides or {}))  # full gate, default thresholds
    splits, std, Xe, ye, Ie, I_probe, x_probe, diag = GC.load_scenario(scenario, U, R, C, cfg)
    Ig, xg, pinfo = build_gate_probe(ds, splits, std, I_probe, x_probe, config, seed)
    validate_probe(ds, std, Ig, xg, I_probe, x_probe)
    torch.save({"I": Ig.cpu(), "x": xg.cpu(), "info": pinfo}, os.path.join(rd, "gate_probe.pt"))

    t0 = time.time()
    rec = GC.Recorder(C, R, len(splits), rd)          # records candidates/decisions per round
    sc_rec, tl_orig = C.score_candidate, C.train_local
    counts = dict(gate_swaps=0, mono_calls_checked=0, mono_probe_violations=0)

    def score_candidate(*a, **k):                      # swap ONLY the gate probe
        assert "I_probe_phys" in k and "x_probe_norm" in k
        k = dict(k, I_probe_phys=Ig, x_probe_norm=xg)
        counts["gate_swaps"] += 1
        return sc_rec(*a, **k)

    def train_local(*a, **k):                          # L_mono must keep the original probe
        if k.get("I_probe_phys") is not None:
            counts["mono_calls_checked"] += 1
            if k["I_probe_phys"] is not I_probe or k["x_probe_norm"] is not x_probe:
                counts["mono_probe_violations"] += 1
        return tl_orig(*a, **k)

    C.score_candidate, C.train_local = score_candidate, train_local
    try:
        C.set_seed(seed)
        if ds == "pem":
            m, rl, gl, pfl, pcl, gsl, cvl, bb, fb, hd = R.run_pi_sdfl_full(
                splits, std, cfg, seed, Xe, ye, Ie, I_probe, x_probe)
            al = None
        else:
            m, rl, gl, pfl, al, gsl, cvl, pcl, bb, fb, hd = R.run_single(
                splits=splits, std=std, cfg=cfg, seed=seed, X_eval_norm=Xe, y_eval_raw=ye,
                I_eval_phys=Ie, I_probe=I_probe, x_probe=x_probe)
    finally:
        C.score_candidate, C.train_local = sc_rec, tl_orig
        rec.close()
    if counts["mono_probe_violations"] or (config != "orig" and counts["gate_swaps"] == 0):
        raise RuntimeError(f"probe isolation check failed: {counts}")

    torch.save(bb, os.path.join(rd, "best_body.pt"))
    torch.save(fb, os.path.join(rd, "final_body.pt"))
    for name, log in [("gate_log", gl), ("convergence_log", cvl), ("per_client_metrics", pcl),
                      ("gate_client_scores", gsl), ("round_log", rl)]:
        if log:
            pd.DataFrame(log).to_csv(os.path.join(rd, f"{name}.csv"), index=False)
    # evaluation: P0 = default gate probe (same for all configs), P2/P3 = independent probes
    ev = {"best": GC.eval_body(ds, U, C, bb, splits, std, cfg, seed, Xe, ye, Ie, I_probe, x_probe),
          "last": GC.eval_body(ds, U, C, fb, splits, std, cfg, seed, Xe, ye, Ie, I_probe, x_probe)}
    gate = pd.DataFrame(gl)
    meta = dict(scenario=scenario, dataset=ds, config=config, seed=seed, probe=pinfo,
                isolation_counts=counts, scenario_diag=diag, runtime_s=time.time() - t0,
                n_accepted=int(gate["accept"].astype(bool).sum()), torch=torch.__version__)
    json.dump({k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in m.items()},
              open(os.path.join(rd, "final_metrics.json"), "w"), indent=1, default=float)
    json.dump(ev, open(os.path.join(rd, "eval.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(rd, "meta.json"), "w"), indent=1, default=str)
    open(os.path.join(rd, "DONE"), "w").write(time.strftime("%F %T"))
    print(f"done {scenario}/{config}/seed {seed} {time.time()-t0:.0f}s acc={meta['n_accepted']} "
          f"best R2={ev['best']['R2']:.4f} P2={ev['best']['PVR_P2']:.4f} {counts}")
    return rd


if __name__ == "__main__":
    run_one(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else RUNS_ROOT)
