"""
Probe evaluation, step 1b: context-level evaluation on de-duplicated independent contexts.

The five P2 draws were sampled independently, so some test-row contexts appear in more
than one draw (and wind has one duplicate inside a draw). Counting them twice would
overstate the number of independent observations behind the zero-violation bounds.
This script pools all contexts of the five draws of each P2 probe, keeps each unique
context once, and evaluates every saved model on that set. Evaluation only.

Usage:  python step1b_unique_contexts.py pem|nlr|wind
Output: outputs/step1b_unique_ctx_<dataset>.csv  (one row per model x probe)
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_common as PC

name = sys.argv[1]
N_DRAWS = 5
D = PC.load_dataset(name)
C, U, std = D["C"], D["U"], D["std"]
dev = U.DEVICE
EPS = C.EPSILON_MONO
if name == "wind":
    V_MEAN, V_STD = float(std.PHYS_mean), float(std.PHYS_std)
else:
    V_MEAN, V_STD = float(std.I_mean), float(std.I_std)
H_REF, Y_STD = float(std.y_mean), float(std.y_std)
pdir = os.path.join(PC.OUT_ROOT, "outputs", f"probes_{name}")

# ---------------------------------------------------------------- unique-context probes
probes = []
for pn in ["P2_indep_1000", "P2_indep_5000"]:
    Vs, ctx = None, []
    for d in range(N_DRAWS):
        z = np.load(os.path.join(pdir, f"{pn}_d{d}.npz"))
        V, X, u = z["V"], z["X"], z["unit"]
        if Vs is None:
            Vs = V[u == u[0]]                       # the common sweep values
        for k in np.unique(u):
            ctx.append(X[u == k][0, 1:])
    ctx = np.asarray(ctx)
    uniq = np.unique(np.round(ctx, 6), axis=0, return_index=True)[1]
    ctx_u = ctx[np.sort(uniq)]
    K, n = len(ctx_u), len(Vs)
    X = np.repeat(ctx_u, n, axis=0).astype(np.float32)
    V = np.tile(Vs, K).astype(np.float32)
    X = np.concatenate([((V - V_MEAN) / V_STD)[:, None], X], axis=1)
    probes.append((pn, len(ctx), V, X, np.repeat(np.arange(K), n)))
    np.savez_compressed(os.path.join(pdir, f"{pn}_unique.npz"), V=V, X=X, unit=probes[-1][4])
    print(f"[{name}] {pn}: {len(ctx)} sampled contexts -> {K} unique", flush=True)


def point_physics(model, V_np, X_np):
    """Same computation as step1_probe_eval.point_physics."""
    model.eval()
    V = torch.tensor(V_np, dtype=torch.float32, device=dev).requires_grad_(True)
    Xc = torch.tensor(X_np[:, 1:], dtype=torch.float32, device=dev)
    Xp = torch.cat([((V - V_MEAN) / V_STD).unsqueeze(1), Xc], dim=1)
    with torch.enable_grad():
        y = model(V, Xp, I_ref=V_MEAN, H_ref=H_REF, y_std=Y_STD)
        g = torch.autograd.grad(y.sum(), V)[0].detach()
    return g.cpu().numpy(), (y.detach() * Y_STD + H_REF).cpu().numpy()


runs = list(PC.list_runs(D))
runs += [("PI-SDFL-full[last-trusted]", s, os.path.join(r, "final_body.pt"), up, r)
         for m, s, b, up, r in runs
         if m == "PI-SDFL-full" and os.path.exists(os.path.join(r, "final_body.pt"))]

rows = []
for j, (method, seed, bp, use_pi, rdir) in enumerate(runs):
    C.set_seed(seed)
    model, _ = PC.rebuild_eval_model(D, bp, seed, use_pi)
    for pn, n_sampled, V, X, uid in probes:
        g, yp = point_physics(model, V, X)
        viol = g < -EPS
        units = pd.Series(viol).groupby(uid).any()
        rows.append(dict(dataset=name, method=method, seed=seed, probe=pn,
                         n_ctx_sampled=n_sampled, n_ctx_unique=len(units),
                         n_points=len(g), n_viol_points=int(viol.sum()),
                         PVR_unique=float(viol.mean()),
                         ctx_with_viol=int(units.sum()),
                         neg_rate=float((yp < 0).mean())))
    if j % 20 == 0:
        print(f"  {j+1}/{len(runs)} {method} seed {seed}", flush=True)

pd.DataFrame(rows).to_csv(os.path.join(PC.OUT_ROOT, "outputs", f"step1b_unique_ctx_{name}.csv"), index=False)
print(f"[{name}] done")
