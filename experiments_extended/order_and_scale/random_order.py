"""
Per-round randomized traversal order.

Design
  * Warm start = client 1 (as in the default configuration). In every round r the 4 clients are
    visited in a new random order perm_r = default_rng([seed, r, 4242]).permutation(4)
    (identical for the full and accuracy-only gates).
  * Implementation (in memory): the runner's ring loop trains position i with splits[i]; the wrapped
    C.train_local replaces the data of position i by that of client perm_r[i] (data identity), uses
    the client's own seed stream (seed + r*100 + cid + 1, as in order_core), and keeps private heads
    per client: before training, the position model's scalar head is set to the client's stored
    head; afterwards the trained head is stored back. On gate rejection (wrapped
    C.trust_gate_decision) the client heads are rolled back to their values at the start of the
    round (as the runners do per position).
  * Corruption by client identity (pem_f050: in client-4 y_train; B/B4: late corruption from round 8).
  * Gate scoring / evaluation unchanged (order independent: macro mean and worst client).
  * Wind/NLR runners log a per-position "head_before" physics diagnostic before training; with a
    random order that diagnostic refers to the position model, not the client (not used here).
  * The y representation passed by the runner is checked (PEM: transform_y(y_train);
    wind/NLR: normalized y as stored).
Validation: with the identity permutation in every round (RANDOM_ORDER_IDENTITY=1) the code must
reproduce the gate_components / operating_shift runs exactly (python random_order.py VALIDATE).

Usage: python random_order.py <base> <variant> <seed>     (base in order_core.BASES)
"""
import json
import math
import os
import sys
import time
import dataclasses
import importlib

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import order_core as OC  # noqa: E402
GC, SC = OC.GC, OC.SC
ROOT = os.path.join(HERE, "runs_random")
IDENTITY = os.environ.get("RANDOM_ORDER_IDENTITY") == "1"   # validation mode


def perm_for(seed, r):
    if IDENTITY:
        return np.arange(4)
    return np.random.default_rng([int(seed), int(r), 4242]).permutation(4)


def run_dir(base, variant, seed, root=ROOT):
    return os.path.join(root, ("ID_" if IDENTITY else "R_") + base, variant, f"seed_{seed:03d}")


def run_one(base_name, variant, seed, root=ROOT):
    rd = run_dir(base_name, variant, seed, root)
    if os.path.exists(os.path.join(rd, "DONE")):
        print(f"skip (done): {rd}"); return rd
    os.makedirs(rd, exist_ok=True)
    ds, e3scn, corr_c, start = OC.BASES[base_name]
    U, R, C = GC.import_dataset(ds)
    cfg = dataclasses.replace(U.make_config("final"), seeds=(seed,), **GC.VARIANTS[variant])
    base, std, Xe, ye, Ie, Ip, xp, diag = GC.load_scenario(e3scn, U, R, C, cfg)
    Xn = yn = In = None
    y_corr = None
    if base_name in ("B", "B4"):
        Xn, yn, In = SC.new_region_data(C, std)
        CU = importlib.import_module("corrupt_utils")
        cd_c, _ = CU.corrupt_split_current(base[corr_c], frac=SC.FRAC, quantile=R.FIXED_QUANTILE)
        y_corr = std.transform_y(cd_c.y_train)
    splits = list(base)                                    # positions hold clients 1..4 (warm start = client 1)
    pos_of = {id(s.X_train): i for i, s in enumerate(splits)}
    # PEM runner passes std.transform_y(y_train); wind/NLR splits already hold normalized y and are passed as is
    ytr = [std.transform_y(s.y_train) for s in base] if ds == "pem" else [s.y_train for s in base]

    heads, snap, calls, perms, timer = {}, {}, [], {}, dict(train=0.0)
    state = dict(round=-1)
    tl_orig, gd_orig = C.train_local, C.trust_gate_decision

    def train_local(*a, **k):
        X, s, model = k.get("X_norm"), k.get("seed"), k.get("model")
        if id(X) not in pos_of or s == seed:               # warm start (client 1, full data) unchanged
            return tl_orig(*a, **k)
        pos = pos_of[id(X)]
        off = s - seed - 1 - pos
        if off % 100 != 0 or off < 0:
            raise RuntimeError(f"unexpected training seed {s} at position {pos}")
        r = off // 100
        if r != state["round"]:                            # first call of a new round
            if pos != 0:
                raise RuntimeError("round started at a position other than 0")
            state["round"] = r
            if r == 0:                                     # initial heads: client 1 = warm-start head, others 0
                for c in range(4):
                    heads[c] = float(model.alpha_k.detach().item()) if c == 0 else 0.0
            snap.clear(); snap.update(heads)
            perms[r] = perm_for(seed, r)
        c = int(perms[r][pos])
        y_in = k.get("y_norm")                             # check: position data must match the expected y representation
        if not np.allclose(np.asarray(y_in, np.float64), np.asarray(ytr[pos], np.float64)):
            raise RuntimeError("y representation mismatch (normalization)")
        bad = bool(corr_c is not None and c == corr_c and r + 1 >= start)
        new_seed = seed + r * 100 + c + 1
        with torch.no_grad():
            model.alpha_k.fill_(heads[c])
        k = dict(k, X_norm=base[c].X_train, y_norm=(y_corr if bad else ytr[c]), I_phys=base[c].I_train, seed=new_seed)
        if new_seed != s:
            C.set_seed(new_seed)
        t = time.time()
        out = tl_orig(*a, **k)
        timer["train"] += time.time() - t
        heads[c] = float(model.alpha_k.detach().item())
        calls.append(dict(round=r + 1, pos=pos, client=c + 1, seed=new_seed, corrupted=bad))
        return out

    def trust_gate_decision(cand, *a, **k):
        out = gd_orig(cand, *a, **k)
        if not out["accept"]:
            heads.clear(); heads.update(snap)              # roll back the client heads of this round
        return out

    C.train_local, C.trust_gate_decision = train_local, trust_gate_decision
    t0 = time.time()
    rec = GC.Recorder(C, R, len(splits), rd)               # chains to the wrappers above
    try:
        C.set_seed(seed)
        if ds == "pem":
            res = R.run_pi_sdfl_full(splits, std, cfg, seed, Xe, ye, Ie, Ip, xp)
            m, rl, gl, pfl, pcl, gsl, cvl, bb, fb, hd = res
        else:
            res = R.run_single(splits=splits, std=std, cfg=cfg, seed=seed, X_eval_norm=Xe, y_eval_raw=ye,
                               I_eval_phys=Ie, I_probe=Ip, x_probe=xp)
            m, rl, gl, pfl, al, gsl, cvl, pcl, bb, fb, hd = res
    finally:
        rec.close()
        C.train_local, C.trust_gate_decision = tl_orig, gd_orig

    cl = pd.DataFrame(calls)
    for r in range(1, cfg.rounds + 1):                     # checks: each client exactly once per round, in perm order
        got = cl[cl["round"] == r].sort_values("pos").client.tolist()
        if got != [int(c) + 1 for c in perms[r - 1]]:
            raise RuntimeError(f"traversal order wrong in round {r}: {got}")
    if corr_c is not None:
        got = cl[cl.client == corr_c + 1].sort_values("round").corrupted.tolist()
        if got != [r >= start for r in range(1, cfg.rounds + 1)]:
            raise RuntimeError("late-corruption schedule wrong")
    cl.to_csv(os.path.join(rd, "call_log.csv"), index=False)
    torch.save(bb, os.path.join(rd, "best_body.pt"))
    torch.save(fb, os.path.join(rd, "final_body.pt"))
    for name, log in [("gate_log", gl), ("convergence_log", cvl), ("round_log", rl), ("gate_client_scores", gsl)]:
        if log:
            pd.DataFrame(log).to_csv(os.path.join(rd, f"{name}.csv"), index=False)

    def ev_body(b):
        if Xn is not None:
            return SC.eval_full(U, C, b, base, std, cfg, seed, Xe, ye, Ie, Ip, xp, Xn, yn, In)
        return GC.eval_body(ds, U, C, b, base, std, cfg, seed, Xe, ye, Ie, Ip, xp)

    rounds = pd.read_json(os.path.join(rd, "rounds.jsonl"), lines=True).set_index("round")
    ev = {}
    for r in range(cfg.rounds + 1):
        b = torch.load(os.path.join(rd, "candidates", f"round_{r:02d}.pt"), map_location=U.DEVICE, weights_only=False)
        ev[r] = ev_body(b["body"] if isinstance(b, dict) and "body" in b else b)
    rows, trusted = [], 0
    keys = [k for k in ("R2", "PVR_P0", "PVR_P2", "PVR_P3", "NEW_R2", "NEW_RMSE") if k in ev[0]]
    for r in range(cfg.rounds + 1):
        acc = bool(rounds.loc[r, "accept"]) if r > 0 else True
        trusted = r if (r > 0 and acc) else trusted
        row = dict(config=f"R_{base_name}", variant=variant, seed=seed, round=r, accepted=acc, trusted_from=trusted,
                   corrupted_round=bool(corr_c is not None and r >= start),
                   order="-".join(str(int(c) + 1) for c in perms[r - 1]) if r > 0 else "warm")
        for kk in keys:
            row[f"cand_{kk}"], row[f"trusted_{kk}"] = ev[r][kk], ev[trusted][kk]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(rd, "trajectory.csv"), index=False)
    evj = {"best": ev_body(bb), "last": ev_body(fb), "frozen": ev[0]}
    gate = pd.DataFrame(gl)
    meta = dict(base=base_name, variant=variant, seed=seed, dataset=ds, identity=IDENTITY,
                orders={int(r) + 1: [int(c) + 1 for c in p] for r, p in perms.items()},
                n_accepted=int(gate["accept"].astype(bool).sum()) if "accept" in gate else None,
                runtime_s=time.time() - t0, time_train_s=timer["train"], torch=torch.__version__, device=str(U.DEVICE),
                thresholds=dict(tau_pvr=cfg.tau_pvr, tau_mag=cfg.tau_mag, epsilon_r2=cfg.epsilon_r2))
    json.dump({k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in m.items()},
              open(os.path.join(rd, "final_metrics.json"), "w"), indent=1, default=float)
    json.dump(evj, open(os.path.join(rd, "eval.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(rd, "meta.json"), "w"), indent=1, default=str)
    open(os.path.join(rd, "DONE"), "w").write(time.strftime("%F %T"))
    print(f"done R_{base_name}/{variant}/{seed} {time.time()-t0:.0f}s acc={meta['n_accepted']} "
          f"best R2={evj['best']['R2']:.4f} P2={evj['best']['PVR_P2']:.4f} last P2={evj['last']['PVR_P2']:.4f}")
    return rd


def validate(bases=("pem_f050", "B"), out_name="validation_random.json"):
    """Identity permutation must reproduce the gate_components / operating_shift runs exactly."""
    import validate_order_core as V
    out = []
    for b in bases:
        d = run_dir(b, "full", 0)
        exp, scn = V.REF[b]
        dr = os.path.join(OC.REV, exp, "runs", scn, "full", "seed_000")
        nbad = 0
        for r in range(21):
            x, y = V.load_body(os.path.join(d, "candidates", f"round_{r:02d}.pt")), V.load_body(os.path.join(dr, "candidates", f"round_{r:02d}.pt"))
            nbad += sum(not torch.equal(x[k], y[k]) for k in x)
        a1 = pd.read_json(os.path.join(d, "rounds.jsonl"), lines=True).accept.astype(bool).tolist()
        a2 = pd.read_json(os.path.join(dr, "rounds.jsonl"), lines=True).accept.astype(bool).tolist()
        e1, e2 = json.load(open(os.path.join(d, "eval.json"))), json.load(open(os.path.join(dr, "eval.json")))
        md = max(abs(float(e1[bd][k]) - float(v)) for bd in ("best", "last") for k, v in e2[bd].items()
                 if isinstance(v, (int, float)) and k in e1[bd])
        out.append(dict(base=b, n_tensor_mismatch=nbad, decisions_identical=a1 == a2, eval_max_absdiff=md,
                        exact=(nbad == 0 and a1 == a2 and md == 0.0)))
    res = dict(PASS=all(o["exact"] for o in out), checks=out)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "logs", out_name), "w"), indent=1)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "VALIDATE":
        validate()
    elif sys.argv[1] == "VALIDATE_WN":                    # wind / NLR identity check
        validate(("wind_clean", "nlr_clean"), "validation_random_wind_nlr.json")
    else:
        run_one(sys.argv[1], sys.argv[2], int(sys.argv[3]))
