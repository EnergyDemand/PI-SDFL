"""
Client order, warm-start client, ring size and partial participation.

Mechanism (all in memory; the runner code is executed unchanged):
  * the ring is the order of the `splits` list -> a reordered / partitioned list is passed;
  * C.train_local and C.score_candidate are wrapped. Each call is identified by data identity
    (X_train / X_calib object of a split) and its random seed is remapped from ring position to
    the client's canonical id:  seed + r*100 + cid + 1 (training), seed + r*100 + 50 + cid (gate
    scoring), seed + 99000 + cid (initial scoring). So every client keeps the same seed stream in
    every order. In the default configuration cid == position, i.e. all calls are unchanged and
    the gate_components / operating_shift runs are reproduced exactly (validate_order_core.py);
  * late corruption (shift conditions B/B4): y_norm of the corrupted client is replaced from
    round 8 (as in operating_shift/shift_core.py);
  * ring size, PEM and wind: K/4 random disjoint parts of every train/calib/audit/test set
    (fixed seeds). NLR: nodes are groups of the separate experimental runs of each client (each
    run has its own chronological split), so no rows are split:
      K = 8 : each client split into 2 groups of its own runs
              c1: 200 kW | 400 kW;  c2: 100 % (part 1+2) | 25 % + 50 %;  c3: control A | control C;
              c4: raw | average
      K = 20: one node per experimental run (2 + 4 + 12 + 2).
    In all cases the warm start uses the full training data of the first client;
  * partial participation: a skipped client passes the body on unchanged (no training call);
  * evaluation always uses the canonical 4-client splits (same evaluation protocol for all configs).

Usage: python order_core.py <config_name> <variant> <seed> [root]
"""
import copy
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
REV = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REV, "gate_components"))
sys.path.insert(0, os.path.join(REV, "operating_shift"))
import gate_core as GC  # noqa: E402
import shift_core as SC  # noqa: E402

RUNS_ROOT = os.path.join(HERE, "runs")
BASES = {   # base -> (dataset, gate_core scenario to load, corrupted canonical client or None, late start)
    "pem_clean": ("pem", "pem_clean", None, None),
    "pem_f050": ("pem", "pem_f050", None, None),           # corruption already in client-4 y_train
    "B4": ("pem", "pem_shift", 3, 8),                     # = shift_core B4_shift_late_c4
    "B": ("pem", "pem_shift", 2, 8),                      # = shift_core B_shift_late
    "wind_clean": ("wind", "wind_clean", None, None),
    "nlr_clean": ("nlr", "nlr_clean", None, None),
}
PERMS = [(0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1)]          # Part A (default = 0,1,2,3)
ROTS = [(1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2)]                                        # Part B
NLR_NORM = os.path.join(GC.PROJECT, "data", "nlr_processed", "splits_normalized")


def oname(o):
    return "o" + "".join(str(i + 1) for i in o)


def build_configs():
    cf = {}
    for b, perms, vs in [("pem_f050", PERMS, ("full", "acc_only")), ("B4", PERMS, ("full", "acc_only")),
                         ("B", PERMS, ("full", "acc_only")), ("wind_clean", PERMS, ("full",)),
                         ("nlr_clean", PERMS, ("full",))]:
        for o in perms:
            cf[f"A_{b}_{oname(o)}"] = dict(part="A", base=b, order=o, K=4, p=1.0, variants=vs)
    for b in ["pem_clean", "pem_f050", "wind_clean", "nlr_clean"]:
        for o in ROTS:
            cf[f"B_{b}_{oname(o)}"] = dict(part="B", base=b, order=o, K=4, p=1.0, variants=("full",))
    for b, vs in [("pem_clean", ("full",)), ("pem_f050", ("full", "acc_only")), ("wind_clean", ("full",))]:
        for K in (8, 16):
            cf[f"C_{b}_K{K}"] = dict(part="C", base=b, order=(0, 1, 2, 3), K=K, p=1.0, variants=vs)
        for p in (0.75, 0.5):
            cf[f"D_{b}_p{int(p*100)}"] = dict(part="D", base=b, order=(0, 1, 2, 3), K=4, p=p, variants=vs)
    for K in (8, 20):
        cf[f"C_nlr_clean_K{K}"] = dict(part="C", base="nlr_clean", order=(0, 1, 2, 3), K=K, p=1.0, variants=("full",),
                                       groups=f"K{K}")
    for p in (0.75, 0.5):
        cf[f"D_nlr_clean_p{int(p*100)}"] = dict(part="D", base="nlr_clean", order=(0, 1, 2, 3), K=4, p=p, variants=("full",))
    # validation configs: default configuration through this code (validate_order_core.py)
    for b in ["pem_f050", "B4", "B", "wind_clean", "nlr_clean", "pem_clean"]:
        cf[f"V_{b}_default"] = dict(part="V", base=b, order=(0, 1, 2, 3), K=4, p=1.0, variants=("full", "acc_only"))
    cf["V_nlr_clean_K4_groups"] = dict(part="V", base="nlr_clean", order=(0, 1, 2, 3), K=4, p=1.0, variants=("full",),
                                       groups="K4")
    return cf


# ---------------------------------------------------------------- NLR rings from experimental runs
def _ctrl(e):
    return "A" if "-A_" in e else "C"


K8_SPLIT = {0: lambda e: e.endswith("-200.csv"), 1: lambda e: "_100part" in e,
            2: lambda e: _ctrl(e) == "A", 3: lambda e: "_raw_" in e}


def exp_labels(cid, part):
    return pd.read_csv(os.path.join(NLR_NORM, f"client{cid + 1}_{part}_normalized.csv"),
                       usecols=["experiment", "current"])


def build_groups(kind):
    """-> {client: [[experiment names of node 1], [node 2], ...]}"""
    out = {}
    for c in range(4):
        names = sorted(exp_labels(c, "train").experiment.unique())
        if kind == "K4":
            out[c] = [names]
        elif kind == "K20":
            out[c] = [[n] for n in names]
        elif kind == "K8":
            f = K8_SPLIT[c]
            a, b = [n for n in names if f(n)], [n for n in names if not f(n)]
            if not a or not b:
                raise RuntimeError(f"empty K8 group for client {c+1}")
            out[c] = [a, b]
    return out


def partition_by_experiment(cd, cid, groups):
    res = []
    lab = {s: exp_labels(cid, s) for s in ("train", "calib", "audit", "test")}
    for s, df in lab.items():                         # row alignment check (labels <-> loaded arrays)
        X = getattr(cd, f"X_{s}")
        if len(df) != len(X) or not np.allclose(df.current.to_numpy(np.float64), X[:, 0].astype(np.float64), atol=1e-5):
            raise RuntimeError(f"experiment labels not aligned with data: client {cid+1} {s}")
    for g in groups:
        idx = {s: (np.where(lab[s].experiment.isin(g).to_numpy())[0], len(lab[s])) for s in lab}
        for s, (ix, n) in idx.items():
            if len(ix) == 0:
                raise RuntimeError(f"empty {s} set for client {cid+1} group {g}")
        p = _subset(cd, idx)
        p.n_train = len(p.y_train)
        res.append(p)
    if sorted(sum(groups, [])) != sorted(lab["train"].experiment.unique()):
        raise RuntimeError("groups do not cover all experiments exactly once")
    return res


CONFIGS = build_configs()


def run_dir(cfgname, variant, seed, root=RUNS_ROOT):
    return os.path.join(root, cfgname, variant, f"seed_{seed:03d}")


def _subset(cd, idx_by_set):
    new = copy.copy(cd)
    names = getattr(type(cd), "__slots__", None) or list(vars(cd))
    for attr in names:
        if not hasattr(cd, attr):
            continue
        v = getattr(cd, attr)
        for s, idx in idx_by_set.items():
            if attr.endswith("_" + s) and isinstance(v, np.ndarray) and len(v) == idx_by_set[s][1]:
                setattr(new, attr, v[idx[0]])
    return new


def partition(cd, parts, cid):
    """Split every train/calib/audit/test set of client `cid` into `parts` disjoint random parts."""
    out = [dict() for _ in range(parts)]
    for s in ("train", "calib", "audit", "test"):
        n = len(getattr(cd, f"y_{s}"))
        perm = np.random.default_rng(7000 + 10 * cid + ["train", "calib", "audit", "test"].index(s)).permutation(n)
        for j, chunk in enumerate(np.array_split(perm, parts)):
            out[j][s] = (np.sort(chunk), n)
    res = []
    for j in range(parts):
        p = _subset(cd, out[j])
        if hasattr(p, "n_train"):
            p.n_train = len(p.y_train)
        res.append(p)
    return res


def participation(seed, r, K, p):
    rng = np.random.default_rng([int(seed), int(r), 777])
    m = rng.random(K) < p
    if not m.any():
        m[rng.integers(K)] = True
    return m


def run_one(cfgname, variant, seed, root=RUNS_ROOT):
    spec = CONFIGS[cfgname]
    rd = run_dir(cfgname, variant, seed, root)
    if os.path.exists(os.path.join(rd, "DONE")):
        print(f"skip (done): {rd}")
        return rd
    os.makedirs(rd, exist_ok=True)
    ds, e3scn, corr_c, start = BASES[spec["base"]]
    U, R, C = GC.import_dataset(ds)
    cfg = dataclasses.replace(U.make_config("final"), seeds=(seed,), **GC.VARIANTS[variant])
    base, std, Xe, ye, Ie, Ip, xp, diag = GC.load_scenario(e3scn, U, R, C, cfg)
    Xn = yn = In = None
    y_corr = None
    if spec["base"] in ("B", "B4"):
        Xn, yn, In = SC.new_region_data(C, std)
        CU = importlib.import_module("corrupt_utils")
        cd_c, _ = CU.corrupt_split_current(base[corr_c], frac=SC.FRAC, quantile=R.FIXED_QUANTILE)
        y_corr = std.transform_y(cd_c.y_train)

    # ring: list of (split, canonical id, original client)
    groups = build_groups(spec["groups"]) if spec.get("groups") else None
    ring = []
    if groups is not None:                            # NLR: nodes = groups of experimental runs
        for c in spec["order"]:
            for sp in partition_by_experiment(base[c], c, groups[c]):
                ring.append((sp, len(ring), c))
        K = len(ring)
        per = max(sum(1 for _, _, oc in ring if oc == c) for c in range(4))
        if K != spec["K"]:
            raise RuntimeError(f"ring size {K} != {spec['K']}")
    else:                                             # PEM / wind: K/4 random parts per client
        K, per = spec["K"], spec["K"] // 4
        for c in spec["order"]:
            parts = [base[c]] if per == 1 else partition(base[c], per, c)
            for j, sp in enumerate(parts):
                ring.append((sp, c * per + j, c))
    splits = [s for s, _, _ in ring]
    cid_train = {id(s.X_train): (pos, cid, oc) for pos, (s, cid, oc) in enumerate(ring)}
    cid_calib = {id(s.X_calib): (pos, cid, oc) for pos, (s, cid, oc) in enumerate(ring)}
    ws = base[spec["order"][0]]                                   # warm-start client = first original client
    # The PEM runner passes std.transform_y(y_train); wind/NLR splits already store normalized y.
    warm_full = (ws.X_train, std.transform_y(ws.y_train) if ds == "pem" else ws.y_train, ws.I_train)
    hashes = {f"client{c+1}_ytrain": float(np.asarray(base[c].y_train, np.float64).sum()) for c in range(4)}
    if y_corr is not None:
        hashes["corrupted_ynorm_sum"] = float(np.asarray(y_corr, np.float64).sum())

    calls, scores, timer = [], [], dict(train=0.0, score=0.0)
    tl_orig, sc_orig = C.train_local, C.score_candidate

    def train_local(*a, **k):
        X = k.get("X_norm")
        s = k.get("seed")
        if id(X) in cid_train and s == seed and spec["K"] > 4 and k.get("n_epochs") == cfg.pretrain_ep:
            pos, cid, oc = cid_train[id(X)]
            yin = np.round(np.asarray(k["y_norm"], np.float64), 5)  # the node's y must lie in warm_full y
            if not np.isin(yin, np.round(np.asarray(warm_full[1], np.float64), 5)).all():
                raise RuntimeError("warm-start y representation mismatch")
            k = dict(k, X_norm=warm_full[0], y_norm=warm_full[1], I_phys=warm_full[2])
            calls.append(dict(kind="pretrain", round=0, pos=pos, cid=cid, client=oc + 1, full_client_data=True))
            return tl_orig(*a, **k)
        if id(X) in cid_train and s != seed:
            pos, cid, oc = cid_train[id(X)]
            off = s - seed - 1 - pos
            if off % 100 != 0 or off < 0:
                raise RuntimeError(f"unexpected training seed {s} at position {pos}")
            r = off // 100
            new_seed = seed + r * 100 + cid + 1
            part_ = bool(participation(seed, r, K, spec["p"])[cid]) if spec["p"] < 1 else True
            bad = bool(corr_c is not None and oc == corr_c and r + 1 >= start)
            calls.append(dict(kind="train", round=r + 1, pos=pos, cid=cid, client=oc + 1, seed=new_seed,
                              participated=part_, corrupted=bad))
            if not part_:
                return {"l_data": float("nan"), "l_mono": float("nan"), "l_anchor": 0.0}
            if bad:
                k = dict(k, y_norm=y_corr)
            if new_seed != s:
                C.set_seed(new_seed)          # only when remapped; default configuration = unchanged call
            t = time.time()
            out = tl_orig(*a, **dict(k, seed=new_seed))
            timer["train"] += time.time() - t
            return out
        if id(X) in cid_train and s == seed:
            pos, cid, oc = cid_train[id(X)]
            calls.append(dict(kind="pretrain", round=0, pos=pos, cid=cid, client=oc + 1, full_client_data=(per == 1)))
        return tl_orig(*a, **k)

    def score_candidate(*a, **k):
        X = k.get("X_calib_norm")
        if id(X) in cid_calib:
            pos, cid, oc = cid_calib[id(X)]
            s = k["seed"]
            if s - seed >= 99000:
                new = seed + 99000 + cid
            else:
                off = s - seed - 50 - pos
                if off % 100 != 0:
                    raise RuntimeError(f"unexpected gate seed {s} at position {pos}")
                new = seed + off + 50 + cid
            scores.append(dict(pos=pos, cid=cid, seed=new))
            t = time.time()
            out = sc_orig(*a, **dict(k, seed=new))
            timer["score"] += time.time() - t
            return out
        return sc_orig(*a, **k)

    C.train_local, C.score_candidate = train_local, score_candidate
    t0 = time.time()
    rec = GC.Recorder(C, R, len(splits), rd)        # created after the wrappers above, so it chains to them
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
        C.train_local, C.score_candidate = tl_orig, sc_orig

    # ---- run-level checks (order, corruption schedule, participation, partitions)
    cl = pd.DataFrame(calls)
    tr = cl[cl.kind == "train"]
    exp_seq = [cid for _, cid, _ in ring]
    for r in range(1, cfg.rounds + 1):
        if list(tr[tr["round"] == r].cid) != exp_seq:
            raise RuntimeError(f"ring order wrong in round {r}")
    pre = cl[cl.kind == "pretrain"]
    if len(pre) != 1 or int(pre.client.iloc[0]) != spec["order"][0] + 1 or not bool(pre.full_client_data.iloc[0]):
        raise RuntimeError(f"warm-start check failed: {pre.to_dict('records')}")
    if corr_c is not None:
        got = tr[tr.client == corr_c + 1].corrupted.tolist()
        if got != [r >= start for r in range(1, cfg.rounds + 1)]:
            raise RuntimeError("late-corruption schedule wrong")
    if spec["p"] < 1:
        for r in range(1, cfg.rounds + 1):
            want = participation(seed, r - 1, K, spec["p"])
            got = tr[tr["round"] == r].sort_values("cid").participated.to_numpy()
            if not np.array_equal(want, got) or not got.any():
                raise RuntimeError(f"participation schedule wrong in round {r}")
    if per > 1:
        for c in range(4):
            ps = [s for s, _, oc in ring if oc == c]
            for st in ("train", "calib", "audit", "test"):
                a = np.sort(np.concatenate([getattr(p, f"y_{st}") for p in ps]))
                if not np.array_equal(a, np.sort(getattr(base[c], f"y_{st}"))):
                    raise RuntimeError(f"partition union mismatch client {c+1} {st}")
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
        row = dict(config=cfgname, variant=variant, seed=seed, round=r, accepted=acc, trusted_from=trusted,
                   corrupted_round=bool(corr_c is not None and r >= start),
                   n_participants=int(tr[tr["round"] == r].participated.sum()) if r > 0 else None)
        for k in keys:
            row[f"cand_{k}"], row[f"trusted_{k}"] = ev[r][k], ev[trusted][k]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(rd, "trajectory.csv"), index=False)
    evj = {"best": ev_body(bb), "last": ev_body(fb), "frozen": ev[0]}
    gate = pd.DataFrame(gl)
    nparam = int(sum(v.numel() for v in bb.values()))
    meta = dict(groups_used={str(c + 1): [sorted(set(g)) for g in groups[c]] for c in range(4)} if groups else None,
                warm_start_y="raw->transform_y" if ds == "pem" else "normalized as stored",
                config=cfgname, spec={k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()},
                variant=variant, seed=seed, dataset=ds, ring_cids=exp_seq, ring_clients=[oc + 1 for _, _, oc in ring],
                n_accepted=int(gate["accept"].astype(bool).sum()) if "accept" in gate else None,
                runtime_s=time.time() - t0, time_train_s=timer["train"], time_gate_s=timer["score"],
                n_gate_scorings=len(scores), body_params=nparam, body_bytes_fp32=4 * nparam,
                data_hashes=hashes, torch=torch.__version__, device=str(U.DEVICE),
                thresholds=dict(tau_pvr=cfg.tau_pvr, tau_mag=cfg.tau_mag, epsilon_r2=cfg.epsilon_r2))
    json.dump({k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in m.items()},
              open(os.path.join(rd, "final_metrics.json"), "w"), indent=1, default=float)
    json.dump(evj, open(os.path.join(rd, "eval.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(rd, "meta.json"), "w"), indent=1, default=str)
    open(os.path.join(rd, "DONE"), "w").write(time.strftime("%F %T"))
    print(f"done {cfgname}/{variant}/{seed} {time.time()-t0:.0f}s acc={meta['n_accepted']} "
          f"best R2={evj['best']['R2']:.4f} P2={evj['best']['PVR_P2']:.4f} last P2={evj['last']['PVR_P2']:.4f}")
    return rd


if __name__ == "__main__":
    run_one(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else RUNS_ROOT)
