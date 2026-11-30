"""
Per-round trajectories of the sequential baselines (Vanilla-Sequential, CWC,
PI-Vanilla-Sequential) on the controlled PEM benchmark and the wind data, so that all
sequential methods (PI-SDFL from gate_components/) are evaluated round by round with the same
protocol: pooled-head test R2 + PVR on P0 and on the independent probes P2 (held-out contexts)
and P3, each with the method's own architecture (hard guard only for the PI methods).

The baseline runners of src_elect / src_wind are executed unchanged; their per-round
evaluation hook (eval_per_client_at_round, called with the end-of-round shared body) is
wrapped to save that body. Round 0 = body after the warm start.
Check: the convergence_log.csv of each run is compared with the one in results/.

Usage: python baseline_trajectories.py <pem|wind> <Vanilla-Sequential|CWC|PI-Vanilla-Sequential> <seed>
"""
import dataclasses, importlib, json, os, sys, time
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REV, "gate_components"))
import gate_core as GC  # noqa: E402
OUT = os.path.join(HERE, "runs_baselines")
MOD = {("pem", "Vanilla-Sequential"): "run_vanilla_sequential", ("pem", "CWC"): "run_cwc",
       ("pem", "PI-Vanilla-Sequential"): "run_pi_vanilla_sequential",
       ("wind", "Vanilla-Sequential"): "run_wind_vanilla_sequential", ("wind", "CWC"): "run_wind_cwc",
       ("wind", "PI-Vanilla-Sequential"): "run_wind_pi_vanilla_sequential"}
USE_PI = {"Vanilla-Sequential": False, "CWC": False, "PI-Vanilla-Sequential": True}
SCN = {"pem": "pem_clean", "wind": "wind_clean"}
ORIG = {"pem": "pem/final", "wind": "wind/clean"}


def eval_body(ds, U, C, body, splits, std, cfg, seed, Xe, ye, Ie, Ip, xp, use_pi):
    """As gate_core.eval_body, but with the method's own architecture (use_pi) instead of always the hard guard."""
    C.set_seed(seed)
    model = U.global_eval_model(body, splits, std, cfg, seed, use_pi)
    gm = C.evaluate_model(model, Xe, ye, Ie, std, Ip, xp, U.DEVICE)
    out = dict(R2=float(gm["R2"]), PVR_P0=float(gm["mono_viol_rate"]))
    VM, VS, HR, YS = GC._phys_consts(ds, std)
    for tag, f in [("P2", "P2_indep_5000_unique.npz"), ("P3", "P3_test_points_d0.npz")]:
        z = np.load(os.path.join(GC.PROBE_DIR, f"probes_{ds}", f))
        V = torch.tensor(z["V"], dtype=torch.float32, device=U.DEVICE).requires_grad_(True)
        Xc = torch.tensor(z["X"][:, 1:], dtype=torch.float32, device=U.DEVICE)
        Xp = torch.cat([((V - VM) / VS).unsqueeze(1), Xc], 1)
        model.eval()
        with torch.enable_grad():
            y = model(V, Xp, I_ref=VM, H_ref=HR, y_std=YS)
            g = torch.autograd.grad(y.sum(), V)[0].detach().cpu().numpy()
        out[f"PVR_{tag}"] = float((g < -C.EPSILON_MONO).mean())
    return out


def run_one(ds, method, seed):
    rd = os.path.join(OUT, ds, method, f"seed_{seed:03d}")
    if os.path.exists(os.path.join(rd, "DONE")):
        return
    os.makedirs(os.path.join(rd, "candidates"), exist_ok=True)
    U, R, C = GC.import_dataset(ds)
    M = importlib.import_module(MOD[(ds, method)])
    cfg = dataclasses.replace(U.make_config("final"), seeds=(seed,))
    splits, std, Xe, ye, Ie, Ip, xp, _ = GC.load_scenario(SCN[ds], U, R, C, cfg)
    saved = {}
    tl, ev = C.train_local, M.eval_per_client_at_round

    def train_local(*a, **k):
        out = tl(*a, **k)
        if 0 not in saved and k.get("seed") == seed and k.get("n_epochs") == cfg.pretrain_ep:
            saved[0] = C.clone_state(k["model"].get_body_state())
        return out

    def eval_hook(model, *a, **k):
        r = a[-1] if len(a) >= 6 else k["round_n"]
        saved[int(r)] = C.clone_state(model.get_body_state())
        return ev(model, *a, **k)

    C.train_local, M.eval_per_client_at_round = train_local, eval_hook
    try:
        C.set_seed(seed)
        res = M.run(splits, std, cfg, seed, Xe, ye, Ie, Ip, xp)
    finally:
        C.train_local, M.eval_per_client_at_round = tl, ev
    cvl = res[5]
    pd.DataFrame(cvl).to_csv(os.path.join(rd, "convergence_log.csv"), index=False)
    if sorted(saved) != list(range(cfg.rounds + 1)):
        raise RuntimeError(f"missing round bodies: {sorted(saved)}")
    rows = []
    for r in range(cfg.rounds + 1):
        torch.save(saved[r], os.path.join(rd, "candidates", f"round_{r:02d}.pt"))
        rows.append(dict(ds=ds, method=method, seed=seed, round=r,
                         **eval_body(ds, U, C, saved[r], splits, std, cfg, seed, Xe, ye, Ie, Ip, xp, USE_PI[method])))
    pd.DataFrame(rows).to_csv(os.path.join(rd, "traj_eval.csv"), index=False)
    # check against the convergence log of the main run in results/
    orig = os.path.join(GC.PROJECT, "results", ORIG[ds], method, f"seed_{seed:03d}", "convergence_log.csv")
    a, b = pd.read_csv(os.path.join(rd, "convergence_log.csv")), pd.read_csv(orig)
    chk = dict(max_abs_diff_R2=float((a.R2 - b.R2).abs().max()), max_abs_diff_PVR=float((a.PVR - b.PVR).abs().max()),
               torch=torch.__version__)
    json.dump(chk, open(os.path.join(rd, "repro_check.json"), "w"), indent=1)
    open(os.path.join(rd, "DONE"), "w").write(time.strftime("%F %T"))
    print("done", ds, method, seed, chk)


if __name__ == "__main__":
    run_one(sys.argv[1], sys.argv[2], int(sys.argv[3]))
