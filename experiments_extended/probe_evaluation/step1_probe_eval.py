"""
Probe evaluation, step 1: evaluate every saved model on the gate probe, a dense probe,
independent held-out-context probes and real operating points. Evaluation only.

Usage:  python step1_probe_eval.py pem|nlr|wind
Output: outputs/step1_points_<dataset>.csv   (one row per model x probe x draw)
        outputs/probes_<dataset>/*.npz       (exact probes used)

Probes (all use the same monotonicity test: dy_std/dX_phys < -eps_mono):
  P0  original       : the gate probe (PEM 1,250 grid points; NLR/wind 250).
  P1  dense_same_ctx : same contexts as P0, 1,000 sweep values per context.
  P2  indep_1000     : 20 contexts drawn from held-out TEST rows x 50 sweep values,
      indep_5000     : 100 contexts x 50; 5 independent draws each.
  P3  test_points    : the gradient at every real held-out test sample (no sweep).

Correlation-aware counting (for zero-violation bounds, computed in step 2):
  P1/P2: a "unit" is one context (all sweep points of a context are correlated).
  P3   : a "unit" is a block of BLOCK consecutive test samples within a client
         (NLR and wind tests are chronological time series; PEM test is i.i.d.).
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_common as PC

name = sys.argv[1]
N_SWEEP_DENSE = 1000
N_SWEEP_INDEP = 50
CTX_SIZES = {"indep_1000": 20, "indep_5000": 100}
N_DRAWS = 5
BLOCK = 1 if name == "pem" else 50

D = PC.load_dataset(name)
C, U, std = D["C"], D["U"], D["std"]
dev = U.DEVICE
EPS = C.EPSILON_MONO

# physics variable (current or wind speed) standardization constants
if name == "wind":
    V_MEAN, V_STD = float(std.PHYS_mean), float(std.PHYS_std)
else:
    V_MEAN, V_STD = float(std.I_mean), float(std.I_std)
H_REF, Y_STD = float(std.y_mean), float(std.y_std)

I0 = D["I_probe"].detach().cpu().numpy()
X0 = D["x_probe"].detach().cpu().numpy()
V_LO, V_HI = float(I0.min()), float(I0.max())


# ---------------------------------------------------------------- probes
def sweep(contexts, n_sweep):
    """contexts: [K, d] normalized rows (col 0 ignored). Returns V [K*n], X [K*n, d], ctx_id."""
    v = np.linspace(V_LO, V_HI, n_sweep, dtype=np.float32)
    K = contexts.shape[0]
    X = np.repeat(contexts.astype(np.float32), n_sweep, axis=0)
    V = np.tile(v, K)
    X[:, 0] = (V - V_MEAN) / V_STD
    return V, X, np.repeat(np.arange(K), n_sweep)


probes = []  # (probe_name, draw, V, X, unit_id)

# P0 original: contexts = unique non-physics columns
ctx0, ctx0_id = np.unique(np.round(X0[:, 1:], 6), axis=0, return_inverse=True)
probes.append(("P0_original", 0, I0, X0, ctx0_id.ravel()))

# P1 dense, same contexts
ctx0_full = np.concatenate([np.zeros((len(ctx0), 1)), ctx0], axis=1)
V, X, cid = sweep(ctx0_full, N_SWEEP_DENSE)
probes.append(("P1_dense_same_ctx", 0, V, X, cid))

# P2 independent contexts from held-out TEST rows (never used for training/gate)
Xe = D["Xe"]
for pname, k in CTX_SIZES.items():
    for draw in range(N_DRAWS):
        rng = np.random.default_rng(1000 * k + draw)
        idx = rng.choice(len(Xe), size=k, replace=False)
        V, X, cid = sweep(Xe[idx], N_SWEEP_INDEP)
        probes.append((f"P2_{pname}", draw, V, X, cid))

# P3 real test points: gradient at the actual operating point; blocks within client
Ie = D["Ie"].astype(np.float32)
sizes = [len(U._client_eval_split(cd)[2]) for cd in D["splits"]] if name != "pem" else [len(Ie)]
blk = np.concatenate([np.arange(n) // BLOCK + 10_000 * c for c, n in enumerate(sizes)])
assert len(blk) == len(Ie), (len(blk), len(Ie))
probes.append(("P3_test_points", 0, Ie, Xe.astype(np.float32), blk))

pdir = os.path.join(PC.OUT_ROOT, "outputs", f"probes_{name}")
os.makedirs(pdir, exist_ok=True)
for pn, dr, V, X, uid in probes:
    np.savez_compressed(os.path.join(pdir, f"{pn}_d{dr}.npz"), V=V, X=X, unit=uid)
print(f"[{name}] device={dev} sweep range=[{V_LO:.2f},{V_HI:.2f}] "
      f"probes: " + ", ".join(f"{p[0]}:{len(p[2])}" for p in probes if p[1] == 0))


# ---------------------------------------------------------------- per-point gradients
def point_physics(model, V_np, X_np):
    model.eval()
    V = torch.tensor(V_np, dtype=torch.float32, device=dev).requires_grad_(True)
    Xc = torch.tensor(X_np[:, 1:], dtype=torch.float32, device=dev)
    Xp = torch.cat([((V - V_MEAN) / V_STD).unsqueeze(1), Xc], dim=1)
    with torch.enable_grad():
        y = model(V, Xp, I_ref=V_MEAN, H_ref=H_REF, y_std=Y_STD)
        g = torch.autograd.grad(y.sum(), V)[0].detach()
    y_phys = y.detach() * Y_STD + H_REF
    return g.cpu().numpy(), y_phys.cpu().numpy()


# ---------------------------------------------------------------- evaluate all models
runs = list(PC.list_runs(D))
# add PI-SDFL's last trusted (final) body as a second accepted model
extra = []
for method, seed, bp, use_pi, rdir in runs:
    if method == "PI-SDFL-full":
        fb = os.path.join(rdir, "final_body.pt")
        if os.path.exists(fb):
            extra.append(("PI-SDFL-full[last-trusted]", seed, fb, use_pi, rdir))
runs += extra

rows = []
for j, (method, seed, bp, use_pi, rdir) in enumerate(runs):
    C.set_seed(seed)
    model, _ = PC.rebuild_eval_model(D, bp, seed, use_pi)
    for pn, dr, V, X, uid in probes:
        g, yp = point_physics(model, V, X)
        viol = g < -EPS
        units = pd.Series(viol).groupby(uid).any()
        rows.append(dict(
            dataset=name, method=method, seed=seed, probe=pn, draw=dr,
            n_points=len(g), n_units=len(units),
            PVR=viol.mean(),
            ViolMag=float(np.abs(g[viol]).mean()) if viol.any() else 0.0,
            ViolMagMax=float(np.abs(g[viol]).max()) if viol.any() else 0.0,
            neg_rate=float((yp < 0).mean()),
            units_with_viol=int(units.sum()),
            unit_viol_rate=float(units.mean()),
        ))
    if j % 10 == 0:
        print(f"  {j+1}/{len(runs)} {method} seed {seed}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(PC.OUT_ROOT, "outputs", f"step1_points_{name}.csv"), index=False)

# consistency: P0 via this code must equal the physics_metrics() PVR of step 0
chk = pd.read_csv(os.path.join(PC.OUT_ROOT, "outputs", f"step0_reproduce_{name}.csv"))
m = df[df.probe == "P0_original"].merge(chk, on=["method", "seed"])
print(f"[{name}] P0 consistency with step0: max |PVR diff| = {(m.PVR - m.PVR_new).abs().max():.2e}")
