"""
Valid operating shift vs shift + corruption (controlled PEM benchmark).

Conditions (PI-SDFL training loop, run through gate_core.py):
  A_shift           client 4 extends its load range 15-120 A -> 15-150 A (same generator,
                    Faraday law; scenario 'pem_shift' of gate_core). Physically consistent new data.
  B_shift_late      A + current-component corruption (f = 0.50, same quantile as the main
                    corruption experiments) of client 3's y_train from round 8 onwards.
                    Rounds 1-7 are identical to A.
  C_shift_const     A + the same corruption of client 3 in every round.
  B4_shift_late_c4  as B, but the corrupted client is client 4 (the shifted client, last in the ring).
  C4_shift_const_c4 as C, with client 4 corrupted. B4/C4 test whether the position of the
                    corrupted client in the ring affects detection.
  Note: the diagnostic labels of corrupt_utils ('corrupted_client_file' etc.) always name
  client 4; the corrupted split is the one passed in (see meta.json corrupt_client_index).
Gate variants (thresholds only, as in gate_core): full | acc_only | phys_only | always_accept.
Frozen-Reference = the warm-start body (round_00): same warm start, never updated, evaluated
with the same protocol.

Corruption switch: C.train_local is wrapped; for the call that trains the corrupted client
(identified by the identity of its X_train AND by the per-call seed seed + r*100 + i + 1)
the normalised target is replaced by the corrupted one when round >= start. Calibration,
audit and test data are never corrupted. Calls are counted and checked (20 per run).

Evaluation per saved body (round 0 warm start, candidates 1-20, best, last):
  global test R2 / PVR_P0 / PVR_P2 / PVR_P3 (gate_core.eval_body), and
  new-region R2 / RMSE on a held-out 120-150 A test set (same generator, seed 905, never
  used for training).

Usage: python shift_core.py <condition> <variant> <seed> [root]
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
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gate_components"))
import gate_core as GC  # noqa: E402

RUNS_ROOT = os.path.join(HERE, "runs")
CONDITIONS = {   # corrupted client index: 2 = client 3, 3 = client 4 (shifted, last in the ring)
    "A_shift": dict(corrupt=False, start=None, client=2),
    "B_shift_late": dict(corrupt=True, start=8, client=2),
    "C_shift_const": dict(corrupt=True, start=1, client=2),
    "B4_shift_late_c4": dict(corrupt=True, start=8, client=3),
    "C4_shift_const_c4": dict(corrupt=True, start=1, client=3),
}
VARIANTS = ["full", "acc_only", "phys_only", "always_accept"]
FRAC = 0.50
NEW_REGION = dict(n=500, I_lo=120, I_hi=150, T_lo=40, T_hi=70, P_lo=1, P_hi=5, noise=0.070, seed=905)


def run_dir(cond, variant, seed, root=RUNS_ROOT):
    return os.path.join(root, cond, variant, f"seed_{seed:03d}")


def new_region_data(C, std):
    sys.path.insert(0, os.path.join(GC.PROJECT, "src_elect"))
    G = importlib.import_module("generate_controlled_pem")
    df = G.generate_site(**NEW_REGION)
    X = df[C.FEATURES].values.astype(np.float32)
    y = df[C.TARGET].values.astype(np.float32)
    return std.transform_X(X), y, X[:, 0]


def eval_full(U, C, body, splits, std, cfg, seed, Xe, ye, Ie, Ip, xp, Xn, yn, In):
    out = GC.eval_body("pem", U, C, body, splits, std, cfg, seed, Xe, ye, Ie, Ip, xp)
    C.set_seed(seed)
    model = U.global_eval_model(body, splits, std, cfg, seed, True)
    m = C.regression_metrics(model, Xn, yn, In, std, U.DEVICE)
    out.update(NEW_R2=float(m["R2"]), NEW_RMSE=float(m["RMSE"]))
    return out


def run_one(cond, variant, seed, root=RUNS_ROOT):
    rd = run_dir(cond, variant, seed, root)
    if os.path.exists(os.path.join(rd, "DONE")):
        print(f"skip (done): {rd}")
        return rd
    os.makedirs(rd, exist_ok=True)
    spec = CONDITIONS[cond]
    U, R, C = GC.import_dataset("pem")
    cfg = dataclasses.replace(U.make_config("final"), seeds=(seed,), **GC.VARIANTS[variant])
    splits, std, Xe, ye, Ie, Ip, xp, diag = GC.load_scenario("pem_shift", U, R, C, cfg)
    Xn, yn, In = new_region_data(C, std)
    y_corr = None
    CORRUPT_CLIENT = spec["client"]
    if spec["corrupt"]:
        CU = importlib.import_module("corrupt_utils")
        cd_c, cdiag = CU.corrupt_split_current(splits[CORRUPT_CLIENT], frac=FRAC, quantile=R.FIXED_QUANTILE)
        y_corr = std.transform_y(cd_c.y_train)
        diag["corruption"] = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in cdiag.items()}
    diag.update(condition=cond, corrupt_client_index=CORRUPT_CLIENT, frac=FRAC, start_round=spec["start"],
                new_region=NEW_REGION)

    t0 = time.time()
    rec = GC.Recorder(C, R, len(splits), rd)
    tl_orig = C.train_local
    calls = []                                         # (round, corrupted?)

    def train_local(*a, **k):
        if k.get("X_norm") is splits[CORRUPT_CLIENT].X_train:
            off = k["seed"] - seed - (CORRUPT_CLIENT + 1)
            if off % 100 != 0:
                raise RuntimeError(f"unexpected seed for corrupted-client call: {k['seed']}")
            rnd = off // 100 + 1
            bad = bool(spec["corrupt"] and rnd >= spec["start"])
            calls.append((rnd, bad))
            if bad:
                k = dict(k, y_norm=y_corr)
        return tl_orig(*a, **k)

    C.train_local = train_local
    try:
        C.set_seed(seed)
        m, rl, gl, pfl, pcl, gsl, cvl, bb, fb, hd = R.run_pi_sdfl_full(splits, std, cfg, seed, Xe, ye, Ie, Ip, xp)
    finally:
        C.train_local = tl_orig
        rec.close()
    if [c[0] for c in calls] != list(range(1, cfg.rounds + 1)):
        raise RuntimeError(f"corrupted-client call schedule wrong: {calls}")
    exp_bad = [bool(spec["corrupt"] and r >= spec["start"]) for r in range(1, cfg.rounds + 1)]
    if [c[1] for c in calls] != exp_bad:
        raise RuntimeError("corruption schedule wrong")

    torch.save(bb, os.path.join(rd, "best_body.pt"))
    torch.save(fb, os.path.join(rd, "final_body.pt"))
    for name, log in [("gate_log", gl), ("convergence_log", cvl), ("per_client_metrics", pcl),
                      ("gate_client_scores", gsl), ("round_log", rl)]:
        if log:
            pd.DataFrame(log).to_csv(os.path.join(rd, f"{name}.csv"), index=False)

    # per-round trajectory: candidate and trusted model (trusted = latest accepted; 0 = warm start)
    rounds = pd.read_json(os.path.join(rd, "rounds.jsonl"), lines=True).set_index("round")
    ev = {}
    for r in range(0, cfg.rounds + 1):
        b = torch.load(os.path.join(rd, "candidates", f"round_{r:02d}.pt"), map_location=U.DEVICE, weights_only=False)
        b = b["body"] if isinstance(b, dict) and "body" in b else b
        ev[r] = eval_full(U, C, b, splits, std, cfg, seed, Xe, ye, Ie, Ip, xp, Xn, yn, In)
    rows, trusted = [], 0
    for r in range(0, cfg.rounds + 1):
        acc = bool(rounds.loc[r, "accept"]) if r > 0 else True
        if r > 0 and acc:
            trusted = r
        row = dict(condition=cond, variant=variant, seed=seed, round=r, accepted=acc, trusted_from=trusted,
                   corrupted_round=bool(r > 0 and exp_bad[r - 1]),
                   accuracy_ok=bool(rounds.loc[r, "accuracy_ok"]) if r > 0 else None,
                   physics_ok=bool(rounds.loc[r, "physics_ok"] and rounds.loc[r, "magnitude_ok"]) if r > 0 else None)
        for k in ("R2", "PVR_P0", "PVR_P2", "PVR_P3", "NEW_R2", "NEW_RMSE"):
            row[f"cand_{k}"], row[f"trusted_{k}"] = ev[r][k], ev[trusted][k]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(rd, "trajectory.csv"), index=False)

    evj = {"best": eval_full(U, C, bb, splits, std, cfg, seed, Xe, ye, Ie, Ip, xp, Xn, yn, In),
           "last": eval_full(U, C, fb, splits, std, cfg, seed, Xe, ye, Ie, Ip, xp, Xn, yn, In),
           "frozen": ev[0]}
    gate = pd.DataFrame(gl)
    meta = dict(condition=cond, variant=variant, seed=seed, scenario_diag=diag,
                thresholds=dict(tau_pvr=cfg.tau_pvr, tau_mag=cfg.tau_mag, epsilon_r2=cfg.epsilon_r2),
                corrupted_client_calls=calls, runtime_s=time.time() - t0,
                n_accepted=int(gate["accept"].astype(bool).sum()), torch=torch.__version__)
    json.dump({k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in m.items()},
              open(os.path.join(rd, "final_metrics.json"), "w"), indent=1, default=float)
    json.dump(evj, open(os.path.join(rd, "eval.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(rd, "meta.json"), "w"), indent=1, default=str)
    open(os.path.join(rd, "DONE"), "w").write(time.strftime("%F %T"))
    print(f"done {cond}/{variant}/seed {seed} {time.time()-t0:.0f}s acc={meta['n_accepted']} "
          f"best NEW_R2={evj['best']['NEW_R2']:.4f} frozen NEW_R2={evj['frozen']['NEW_R2']:.4f} "
          f"best P2={evj['best']['PVR_P2']:.4f}")
    return rd


if __name__ == "__main__":
    run_one(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else RUNS_ROOT)
