"""
Client-level deployment: per-client results with each client's own private head (no training).

For every saved run of the main experiments (results/):
  * per-client numbers   : per_client_metrics.csv (own head, client's own test split, gate probe P0)
  * pooled-head numbers  : final_metrics.json global_* (pooled head, global test set)
  * reproduction check   : rebuild body + own alpha_k from personalized_heads.json and recompute
                           per-client R2/RMSE/PVR_P0 -> must match the CSV
  * independent-probe PVR with each client's own head (held-out-context probe P2),
    plus pooled-head PVR on the same probe for comparison.
Local-only saves no shared body, so only its stored per-client numbers are used.

Usage: python client_eval.py pem_clean|pem_f035|pem_f050|wind_clean|nlr_clean
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REV, "gate_components"))
sys.path.insert(0, os.path.join(REV, "probe_evaluation"))
import gate_core as GC  # noqa: E402
from probe_common import METHODS  # noqa: E402

RES = os.path.join(GC.PROJECT, "results")
RDIRS = {"pem_clean": "pem/final", "pem_f035": "pem/severity_sweep/frac_035",
         "pem_f050": "pem/severity_sweep/frac_050", "wind_clean": "wind/clean", "nlr_clean": "nlr/clean"}
ALL_METHODS = ["PI-SDFL-full", "Vanilla-Sequential", "PI-Vanilla-Sequential", "CWC", "FedAvg",
               "Frozen-Reference", "Centralized", "Local-only"]


def pvr_indep(ds, C, U, model, std):
    VM, VS, HR, YS = GC._phys_consts(ds, std)
    z = np.load(os.path.join(GC.PROBE_DIR, f"probes_{ds}", "P2_indep_5000_unique.npz"))
    dev = U.DEVICE
    V = torch.tensor(z["V"], dtype=torch.float32, device=dev).requires_grad_(True)
    Xc = torch.tensor(z["X"][:, 1:], dtype=torch.float32, device=dev)
    Xp = torch.cat([((V - VM) / VS).unsqueeze(1), Xc], 1)
    model.eval()
    with torch.enable_grad():
        y = model(V, Xp, I_ref=VM, H_ref=HR, y_std=YS)
        g = torch.autograd.grad(y.sum(), V)[0].detach().cpu().numpy()
    return float((g < -C.EPSILON_MONO).mean())


def main(scn):
    ds = GC.SCENARIOS[scn][0]
    U, R, C = GC.import_dataset(ds)
    cfg = U.make_config("final")
    splits, std, Xe, ye, Ie, Ip, xp, _ = GC.load_scenario(scn, U, R, C, cfg)
    rows = []
    for meth in ALL_METHODS:
        mdir = os.path.join(RES, RDIRS[scn], meth)
        if not os.path.isdir(mdir):
            continue
        for sd in sorted(d for d in os.listdir(mdir) if d.startswith("seed_")):
            rd, seed = os.path.join(mdir, sd), int(sd[5:])
            pc = pd.read_csv(os.path.join(rd, "per_client_metrics.csv"))
            fm = json.load(open(os.path.join(rd, "final_metrics.json")))
            use_pi, bfile = METHODS.get(meth, (False, None))
            body = None
            if bfile and os.path.exists(os.path.join(rd, bfile)):
                body = torch.load(os.path.join(rd, bfile), map_location=U.DEVICE, weights_only=False)
            pooled_p2 = np.nan
            if body is not None:
                C.set_seed(seed)
                pooled_p2 = pvr_indep(ds, C, U, U.global_eval_model(body, splits, std, cfg, seed, use_pi), std)
            heads = json.load(open(os.path.join(rd, "personalized_heads.json")))
            for i, cd in enumerate(splits):
                p = pc[pc.client == i].iloc[0]
                r = dict(scenario=scn, method=meth, seed=seed, client=i + 1,
                         own_R2=p.R2, own_RMSE=p.RMSE, own_MAE=p.MAE, own_PVR_P0=p.mono_viol_rate,
                         y_test_std=float(np.std(cd.y_test)), n_test=len(cd.y_test),
                         pooled_R2=fm["global_R2"], pooled_RMSE=fm["global_RMSE"], pooled_PVR_P0=fm["global_mono_viol_rate"],
                         pooled_PVR_P2=pooled_p2, head="shared pooled (centralized reference)" if len(heads) == 1 else "own", own_PVR_P2=np.nan, repro_dR2=np.nan, repro_dPVR_P0=np.nan)
                if body is not None:
                    m = U.new_model(use_pi)
                    m.set_body_state(body)
                    m.alpha_k.data.fill_(float(heads.get(f"client_{i}", heads["client_0"])["alpha_k"]))   # Centralized: one shared pooled head
                    ev = C.evaluate_model(m, cd.X_test, cd.y_test, cd.I_test, std, Ip, xp, U.DEVICE)
                    r["repro_dR2"] = abs(ev["R2"] - p.R2)
                    r["repro_dPVR_P0"] = abs(ev["mono_viol_rate"] - p.mono_viol_rate)
                    r["own_PVR_P2"] = pvr_indep(ds, C, U, m, std)
                rows.append(r)
        print(scn, meth, "done", flush=True)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "data", f"{scn}.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
