"""
Per-round trajectories of one gate_components run (no training). Every saved body
(round_00 = warm start, round_r = candidate of round r) is evaluated with gate_core.eval_body
(pooled-head R2 on test data, PVR on the gate probe P0 and on the independent probes P2/P3).
Trusted model at round r = latest accepted candidate (round_00 if none accepted yet).

Usage: python eval_trajectories.py <scenario> <variant> <seed>
Output: data/<scenario>__<variant>__seed_XXX.csv (one row per round, cand_* and trusted_*)
"""
import dataclasses, os, sys
import pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gate_components"))
import gate_core as GC  # noqa: E402

scn, var, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = os.path.join(HERE, "data", f"{scn}__{var}__seed_{seed:03d}.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
if os.path.exists(out):
    sys.exit(0)
ds = GC.SCENARIOS[scn][0]
src = GC.run_dir(scn, var, seed)
U, R, C = GC.import_dataset(ds)
cfg = dataclasses.replace(U.make_config("final"), seeds=(seed,))
splits, std, Xe, ye, Ie, Ip, xp, _ = GC.load_scenario(scn, U, R, C, cfg)
rec = pd.read_json(os.path.join(src, "rounds.jsonl"), lines=True).set_index("round")
ev = {}
for r in range(0, 21):
    body = torch.load(os.path.join(src, "candidates", f"round_{r:02d}.pt"), map_location=U.DEVICE, weights_only=False)
    body = body["body"] if isinstance(body, dict) and "body" in body else body
    ev[r] = GC.eval_body(ds, U, C, body, splits, std, cfg, seed, Xe, ye, Ie, Ip, xp)
rows, trusted = [], 0
for r in range(0, 21):
    acc = bool(rec.loc[r, "accept"]) if r > 0 else True
    if r > 0 and acc:
        trusted = r
    row = dict(scenario=scn, variant=var, seed=seed, round=r, accepted=acc, trusted_from=trusted)
    for k in ("R2", "PVR_P0", "PVR_P2", "PVR_P3"):
        row[f"cand_{k}"] = ev[r][k]
        row[f"trusted_{k}"] = ev[trusted][k]
    rows.append(row)
pd.DataFrame(rows).to_csv(out, index=False)
print("done", out)
