"""
Gate-component experiment: core module.

The PI-SDFL training loop in src_elect / src_wind / src_nlr is executed unchanged.
Gate variants differ only in the three gate thresholds passed through the
experiment configuration (cfg.tau_pvr / cfg.tau_mag / cfg.epsilon_r2):

    full          tau_pvr=0.05  tau_mag=0.10  eps_r2=0.02   (default PI-SDFL gate)
    acc_only      tau_pvr=inf   tau_mag=inf   eps_r2=0.02
    phys_only     tau_pvr=0.05  tau_mag=0.10  eps_r2=inf
    always_accept tau_pvr=inf   tau_mag=inf   eps_r2=inf    (no gate; its best-R2 body
                                                             = validation-based selection)

Every variant keeps the hard guard, L_mono and the anchor. For every run two bodies
are evaluated: best_body (best audit macro-R2 among accepted candidates, the deployed
model) and final_body (last accepted body).

Instrumentation (no effect on computation): C.score_candidate / C.trust_gate_decision /
R.new_model are wrapped to record, after every round, the candidate body, the client
head values, the gate metrics and the decision (candidates/round_XX.pt + rounds.jsonl).

This module is also used by the other experiments in experiments_extended/.
Each dataset must run in its own process (the dataset modules keep module-level state).

Usage: python gate_core.py <scenario> <variant> <seed> [runs_root]
"""
import dataclasses
import importlib
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.environ.get("PI_SDFL_ROOT", os.path.dirname(os.path.dirname(HERE)))
PROBE_DIR = os.path.join(os.path.dirname(HERE), "probe_evaluation", "outputs")
RUNS_ROOT = os.path.join(HERE, "runs")
INF = float("inf")

VARIANTS = {
    "full":          dict(),
    "acc_only":      dict(tau_pvr=INF, tau_mag=INF),
    "phys_only":     dict(epsilon_r2=INF),
    "always_accept": dict(tau_pvr=INF, tau_mag=INF, epsilon_r2=INF),
}

# scenario -> (dataset, builder spec)
SCENARIOS = {
    "pem_clean":    ("pem", dict(frac=0.0)),
    "pem_f025":     ("pem", dict(frac=0.25)),
    "pem_f035":     ("pem", dict(frac=0.35)),
    "pem_f050":     ("pem", dict(frac=0.50)),
    "pem_shift":    ("pem", dict(shift=True)),              # valid operating shift of client 4
    "wind_clean":   ("wind", dict()),
    "nlr_clean":    ("nlr", dict()),
}

# ------------------------------------------------------------------ dataset loading
_SRC = {"pem": ("src_elect", "experiment_utils", "run_severity_sweep"),
        "wind": ("src_wind", "experiment_utils_wind", "run_wind_pi_sdfl"),
        "nlr": ("src_nlr", "experiment_utils_nlr", "run_nlr_pi_sdfl")}


def import_dataset(ds):
    src, util, runner = _SRC[ds]
    sys.path.insert(0, os.path.join(PROJECT, src))
    U = importlib.import_module(util)
    R = importlib.import_module(runner)
    return U, R, U.C


# ------------------------------------------------------------------ PEM scenario data
SHIFT = dict(n=500, I_lo=15, I_hi=150, T_lo=40, T_hi=70, P_lo=1, P_hi=5, noise=0.070, seed=304)
CLIENT4 = 3


def shifted_client4(U, C, std, cfg):
    """Client 4 extends its operating envelope from 15-120 A to 15-150 A (load increase).
    Generated with the controlled PEM generator (Faraday law, same T/P/noise as client 4), so
    the shift is physically consistent. All partitions of client 4 come from the new regime."""
    sys.path.insert(0, os.path.join(PROJECT, "src_elect"))
    G = importlib.import_module("generate_controlled_pem")
    df = G.generate_site(**SHIFT)
    X = df[C.FEATURES].values.astype(np.float32)
    y = df[C.TARGET].values.astype(np.float32)
    return U.ClientSplit(X, y, std, cfg, seed=0 + CLIENT4), dict(shift=SHIFT)


def load_scenario(scenario, U, R, C, cfg):
    ds, spec = SCENARIOS[scenario]
    if ds == "pem":
        splits, std, Xe, ye, Ie = U.load_data(cfg, eval_file="global_test.csv", split_seed=0)
        diag = {}
        if spec.get("frac", 0.0) > 0:
            CU = importlib.import_module("corrupt_utils")
            splits, d = CU.apply_corruption(splits, frac=spec["frac"], quantile=R.FIXED_QUANTILE)
            diag.update(d)
        if spec.get("shift"):
            cd, d = shifted_client4(U, C, std, cfg)
            splits = splits[:CLIENT4] + [cd] + splits[CLIENT4 + 1:]
            diag.update(d)
        I_probe, x_probe = C.build_probe_grid(std, U.DEVICE)
    else:
        splits, std, Xe, ye, Ie = U.load_data(cfg)
        I_probe, x_probe = U.load_probe(U.DEVICE)
        diag = {}
    return splits, std, Xe, ye, Ie, I_probe, x_probe, diag


# ------------------------------------------------------------------ instrumentation
class Recorder:
    """Wraps C.score_candidate / C.trust_gate_decision / R.new_model (observation only)."""

    def __init__(self, C, R, n_clients, run_dir):
        self.C, self.R, self.n, self.dir = C, R, n_clients, run_dir
        os.makedirs(os.path.join(run_dir, "candidates"), exist_ok=True)
        self.last_body, self.models, self.round = None, [], 0
        self.orig = (C.score_candidate, C.trust_gate_decision, R.new_model)
        self.jsonl = open(os.path.join(run_dir, "rounds.jsonl"), "w")
        rec = self

        def score_candidate(*a, **k):
            body = k["body_state"] if "body_state" in k else a[0]
            if rec.round == 0 and rec.last_body is None:     # warm-start reference (round 0)
                torch.save(body, os.path.join(rec.dir, "candidates", "round_00.pt"))
            rec.last_body = body
            return rec.orig[0](*a, **k)

        def trust_gate_decision(cand, *a, **k):
            out = rec.orig[1](cand, *a, **k)
            rec.round += 1
            heads = [float(m.alpha_k.detach().item()) for m in rec.models]
            torch.save({"body": rec.last_body, "heads": heads},
                       os.path.join(rec.dir, "candidates", f"round_{rec.round:02d}.pt"))
            row = dict(round=rec.round, r2_best=k.get("r2_best", a[0] if a else None),
                       **{kk: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                          for kk, v in cand.items()},
                       heads=heads, **{kk: (bool(v) if isinstance(v, (bool, np.bool_)) else v)
                                       for kk, v in out.items()})
            rec.jsonl.write(json.dumps(row, default=float) + "\n")
            rec.jsonl.flush()
            return out

        def new_model(*a, **k):      # the runner creates its n client models first
            m = rec.orig[2](*a, **k)
            if len(rec.models) < rec.n:
                rec.models.append(m)
            return m

        C.score_candidate, C.trust_gate_decision = score_candidate, trust_gate_decision
        R.new_model = new_model

    def close(self):
        self.C.score_candidate, self.C.trust_gate_decision, self.R.new_model = self.orig
        self.jsonl.close()


# ------------------------------------------------------------------ independent evaluation
def _phys_consts(ds, std):
    if ds == "wind":
        return float(std.PHYS_mean), float(std.PHYS_std), float(std.y_mean), float(std.y_std)
    return float(std.I_mean), float(std.I_std), float(std.y_mean), float(std.y_std)


def eval_body(ds, U, C, body, splits, std, cfg, seed, Xe, ye, Ie, I_probe, x_probe):
    """Global R2 (pooled head, as in the main experiments) + PVR on P0 (gate probe) and on
    the independent probes of probe_evaluation/: P2 (held-out contexts) and P3 (test points)."""
    C.set_seed(seed)
    model = U.global_eval_model(body, splits, std, cfg, seed, True)
    gm = C.evaluate_model(model, Xe, ye, Ie, std, I_probe, x_probe, U.DEVICE)
    out = dict(R2=float(gm["R2"]), PVR_P0=float(gm["mono_viol_rate"]),
               MAG_P0=float(gm["mono_viol_magnitude"]))
    VM, VS, HR, YS = _phys_consts(ds, std)
    dev = U.DEVICE
    for tag, f in [("P2", "P2_indep_5000_unique.npz"), ("P3", "P3_test_points_d0.npz")]:
        z = np.load(os.path.join(PROBE_DIR, f"probes_{ds}", f))
        V = torch.tensor(z["V"], dtype=torch.float32, device=dev).requires_grad_(True)
        Xc = torch.tensor(z["X"][:, 1:], dtype=torch.float32, device=dev)
        Xp = torch.cat([((V - VM) / VS).unsqueeze(1), Xc], 1)
        model.eval()
        with torch.enable_grad():
            y = model(V, Xp, I_ref=VM, H_ref=HR, y_std=YS)
            g = torch.autograd.grad(y.sum(), V)[0].detach().cpu().numpy()
        viol = g < -C.EPSILON_MONO
        units = pd.Series(viol).groupby(z["unit"]).any()
        out[f"PVR_{tag}"] = float(viol.mean())
        out[f"units_viol_{tag}"] = int(units.sum())
        out[f"n_units_{tag}"] = int(len(units))
        out[f"neg_{tag}"] = float(((y.detach() * YS + HR) < 0).float().mean().item())
    return out


# ------------------------------------------------------------------ one run
def run_dir(scenario, variant, seed, root=RUNS_ROOT):
    return os.path.join(root, scenario, variant, f"seed_{seed:03d}")


def run_one(scenario, variant, seed, root=RUNS_ROOT, cfg_overrides=None):
    ds = SCENARIOS[scenario][0]
    rd = run_dir(scenario, variant, seed, root)
    if os.path.exists(os.path.join(rd, "DONE")):
        print(f"skip (done): {rd}")
        return rd
    os.makedirs(rd, exist_ok=True)
    U, R, C = import_dataset(ds)
    cfg = U.make_config("final")
    cfg = dataclasses.replace(cfg, seeds=(seed,), **VARIANTS[variant], **(cfg_overrides or {}))
    splits, std, Xe, ye, Ie, I_probe, x_probe, diag = load_scenario(scenario, U, R, C, cfg)

    t0 = time.time()
    rec = Recorder(C, R, len(splits), rd)
    try:
        C.set_seed(seed)
        if ds == "pem":
            res = R.run_pi_sdfl_full(splits, std, cfg, seed, Xe, ye, Ie, I_probe, x_probe)
            m, rl, gl, pfl, pcl, gsl, cvl, bb, fb, hd = res
            al = None
        else:
            res = R.run_single(splits=splits, std=std, cfg=cfg, seed=seed, X_eval_norm=Xe,
                               y_eval_raw=ye, I_eval_phys=Ie, I_probe=I_probe, x_probe=x_probe)
            m, rl, gl, pfl, al, gsl, cvl, pcl, bb, fb, hd = res
    finally:
        rec.close()

    torch.save(bb, os.path.join(rd, "best_body.pt"))
    torch.save(fb, os.path.join(rd, "final_body.pt"))
    for name, log in [("gate_log", gl), ("convergence_log", cvl), ("per_client_metrics", pcl),
                      ("gate_client_scores", gsl), ("activity_log", al), ("round_log", rl)]:
        if log:
            pd.DataFrame(log).to_csv(os.path.join(rd, f"{name}.csv"), index=False)
    ev = {"best": eval_body(ds, U, C, bb, splits, std, cfg, seed, Xe, ye, Ie, I_probe, x_probe),
          "last": eval_body(ds, U, C, fb, splits, std, cfg, seed, Xe, ye, Ie, I_probe, x_probe)}
    gate = pd.DataFrame(gl)
    meta = dict(scenario=scenario, dataset=ds, variant=variant, seed=seed,
                thresholds=dict(tau_pvr=cfg.tau_pvr, tau_mag=cfg.tau_mag, epsilon_r2=cfg.epsilon_r2),
                scenario_diag=diag, runtime_s=time.time() - t0,
                n_accepted=int(gate["accept"].astype(bool).sum()) if "accept" in gate else None,
                torch=torch.__version__, device=str(U.DEVICE))
    json.dump({k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in m.items()},
              open(os.path.join(rd, "final_metrics.json"), "w"), indent=1, default=float)
    json.dump(ev, open(os.path.join(rd, "eval.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(rd, "meta.json"), "w"), indent=1, default=str)
    open(os.path.join(rd, "DONE"), "w").write(time.strftime("%F %T"))
    print(f"done {scenario}/{variant}/seed {seed} in {time.time()-t0:.0f}s "
          f"best R2={ev['best']['R2']:.4f} P2={ev['best']['PVR_P2']:.4f} | "
          f"last R2={ev['last']['R2']:.4f} P2={ev['last']['PVR_P2']:.4f} | acc={meta['n_accepted']}")
    return rd


if __name__ == "__main__":
    run_one(sys.argv[1], sys.argv[2], int(sys.argv[3]),
            sys.argv[4] if len(sys.argv) > 4 else RUNS_ROOT)
