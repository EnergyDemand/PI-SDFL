"""
Gate-probe replay (no training): would the gate decision on the same candidate change
if a different gate probe were used?

For each saved gate_components candidate (rounds 1-20) of the given scenario/variant/seed,
every client score is recomputed exactly as in training (same body, same calibration
seed), and the calibrated per-client model is additionally evaluated on every alternative
gate probe. Decision under probe p = (max PVR_p <= tau_pvr) & (max ViolMag_p <= tau_mag)
& accuracy_ok, with the accuracy part (R2 vs recorded r2_best) unchanged by the probe.

Validation: the replayed default-probe macro R2 / worst PVR / worst ViolMag must equal the
values recorded during training (rounds.jsonl) to 1e-6; otherwise the row is marked invalid.

Limitation: replay scores each candidate along the recorded trajectory. Once a decision
flips, the real trajectory would diverge; the retraining runs cover that case.

Usage: python probe_replay.py <scenario> <variant> <seed>
Output: replay/<scenario>__<variant>__seed_XXX.csv
"""
import dataclasses
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_sensitivity_core as B  # noqa: E402
GC = B.GC

scenario, variant, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
ds = GC.SCENARIOS[scenario][0]
src = GC.run_dir(scenario, variant, seed)
out_dir = os.path.join(HERE, "replay")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, f"{scenario}__{variant}__seed_{seed:03d}.csv")
if os.path.exists(out):
    print("skip (done)", out); sys.exit(0)
assert os.path.exists(os.path.join(src, "DONE")), f"gate_components run missing: {src}"

U, R, C = GC.import_dataset(ds)
cfg = dataclasses.replace(U.make_config("final"), seeds=(seed,))
splits, std, Xe, ye, Ie, I_probe, x_probe, _ = GC.load_scenario(scenario, U, R, C, cfg)
probes = {c: B.build_gate_probe(ds, splits, std, I_probe, x_probe, c, seed)[:2] for c in B.CONFIGS}
for c, (Ig, xg) in probes.items():
    B.validate_probe(ds, std, Ig, xg, I_probe, x_probe)

extra = {}
orig_eval = C.evaluate_model


def evaluate_model(*a, **k):          # capture the calibrated model; add alt-probe physics
    res = orig_eval(*a, **k)
    model = k["model"] if "model" in k else a[0]
    extra.clear()
    for c, (Ig, xg) in probes.items():
        pm = C.physics_metrics(model, Ig, xg, std, U.DEVICE)
        extra[c] = (pm["mono_viol_rate"], pm["mono_viol_magnitude"])
    return res


C.evaluate_model = evaluate_model
rec = pd.read_json(os.path.join(src, "rounds.jsonl"), lines=True)
rows = []
try:
    for _, rr in rec.iterrows():
        r = int(rr["round"])
        body = torch.load(os.path.join(src, "candidates", f"round_{r:02d}.pt"),
                          map_location=U.DEVICE, weights_only=False)["body"]
        per = []
        for i, cd in enumerate(splits):
            sc = C.score_candidate(
                body_state=body, head_init_val=0.0,
                X_calib_norm=cd.X_calib, y_calib_raw=cd.y_calib, I_calib_phys=cd.I_calib,
                X_audit_norm=cd.X_audit, y_audit_raw=cd.y_audit, I_audit_phys=cd.I_audit,
                I_probe_phys=I_probe, x_probe_norm=x_probe, std=std, device=U.DEVICE,
                seed=seed + (r - 1) * 100 + 50 + i, calib_epochs=cfg.calib_epochs,
                lr_head=cfg.lr_head, use_hard_guard=cfg.use_hard_guard)
            per.append((sc, dict(extra)))
        r2 = float(np.mean([p[0]["R2"] for p in per]))
        pvr0 = float(np.max([p[0]["mono_viol_rate"] for p in per]))
        mag0 = float(np.max([p[0]["mono_viol_magnitude"] for p in per]))
        valid = (abs(r2 - rr["R2_macro"]) < 1e-6 and abs(pvr0 - rr["mono_viol_rate_worst"]) < 1e-6
                 and abs(mag0 - rr["mono_viol_magnitude_worst"]) < 1e-6)
        if variant == "full":                         # replayed decision must equal the real one
            valid = valid and ((pvr0 <= 0.05) and (mag0 <= 0.10) and (r2 >= rr["r2_best"] - 0.02)) == bool(rr["accept"])
        acc_ok = r2 >= rr["r2_best"] - 0.02          # default epsilon_r2; unaffected by the probe
        dec0 = (pvr0 <= 0.05) and (mag0 <= 0.10) and acc_ok
        row = dict(scenario=scenario, variant=variant, seed=seed, round=r, valid=bool(valid),
                   R2_macro=r2, accuracy_ok=bool(acc_ok), pvr_orig=pvr0, mag_orig=mag0,
                   decision_orig=bool(dec0), recorded_accept=bool(rr["accept"]))
        for c in B.CONFIGS:
            pv = float(np.max([p[1][c][0] for p in per]))
            mg = float(np.max([p[1][c][1] for p in per]))
            row[f"pvr_{c}"], row[f"mag_{c}"] = pv, mg
            row[f"decision_{c}"] = bool(pv <= 0.05 and mg <= 0.10 and acc_ok)
        rows.append(row)
finally:
    C.evaluate_model = orig_eval

df = pd.DataFrame(rows)
df.to_csv(out, index=False)
print(f"replay {scenario}/{variant}/seed {seed}: valid {df.valid.mean():.2f}, "
      + ", ".join(f"{c}:{(df[f'decision_{c}'] == df.decision_orig).mean():.2f}" for c in B.CONFIGS))
