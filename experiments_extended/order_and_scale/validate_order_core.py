"""
Equivalence check of order_core.py: in the default configuration (order 1-2-3-4, K = 4, p = 1)
it must reproduce the gate_components / operating_shift runs exactly: every candidate body
(rounds 0-20, bitwise), every gate decision, and every evaluation metric (best / last).
The same check is applied to the NLR experiment-group ring with one group per client
(V_nlr_clean_K4_groups). Runs of the other configurations are listed with their call counts
(their internal order / warm-start / corruption / participation / partition checks raise
inside order_core.py if violated).
Run the V_* configurations first (run_order_scale.py --validate). Writes logs/validation.json.

Usage: python validate_order_core.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
REF = {"pem_f050": ("gate_components", "pem_f050"), "pem_clean": ("gate_components", "pem_clean"), "wind_clean": ("gate_components", "wind_clean"),
       "nlr_clean": ("gate_components", "nlr_clean"), "B4": ("operating_shift", "B4_shift_late_c4"), "B": ("operating_shift", "B_shift_late")}


def load_body(p):
    b = torch.load(p, map_location="cpu", weights_only=False)
    return b["body"] if isinstance(b, dict) and "body" in b else b


def compare(base, variant="full", seed=0, config=None):
    d6 = os.path.join(HERE, "runs", config or f"V_{base}_default", variant, f"seed_{seed:03d}")
    exp, scn = REF[base]
    dr = os.path.join(REV, exp, "runs", scn, variant, f"seed_{seed:03d}")
    res = dict(base=base, config=config or f"V_{base}_default", variant=variant, seed=seed, run_dir=d6, ref_dir=dr)
    if not (os.path.exists(os.path.join(d6, "DONE")) and os.path.exists(os.path.join(dr, "DONE"))):
        res.update(status="missing"); return res
    maxdiff, nbad = 0.0, 0
    for r in range(21):
        a, b = load_body(os.path.join(d6, "candidates", f"round_{r:02d}.pt")), load_body(os.path.join(dr, "candidates", f"round_{r:02d}.pt"))
        for k in a:
            if not torch.equal(a[k], b[k]):
                nbad += 1
                maxdiff = max(maxdiff, float((a[k].float() - b[k].float()).abs().max()))
    acc6 = pd.read_json(os.path.join(d6, "rounds.jsonl"), lines=True).accept.astype(bool).tolist()
    accr = pd.read_json(os.path.join(dr, "rounds.jsonl"), lines=True).accept.astype(bool).tolist()
    e6, er = json.load(open(os.path.join(d6, "eval.json"))), json.load(open(os.path.join(dr, "eval.json")))
    md = 0.0
    for body in ("best", "last"):
        for k, v in er[body].items():
            if isinstance(v, (int, float)) and k in e6[body]:
                md = max(md, abs(float(e6[body][k]) - float(v)))
    res.update(bodies_identical=(nbad == 0), n_tensor_mismatch=nbad, max_body_absdiff=maxdiff,
               decisions_identical=(acc6 == accr), n_decision_diff=int(sum(x != y for x, y in zip(acc6, accr))),
               eval_max_absdiff=md, exact=(nbad == 0 and acc6 == accr and md == 0.0))
    res["status"] = "EXACT" if res["exact"] else "DIFF"
    return res


def main():
    rows = [compare(b) for b in REF] + [compare("nlr_clean", config="V_nlr_clean_K4_groups")]
    smoke = []
    for f in sorted(glob.glob(os.path.join(HERE, "runs", "[ABCD]_*", "*", "seed_*", "DONE"))):
        d = os.path.dirname(f)
        cl = pd.read_csv(os.path.join(d, "call_log.csv"))
        smoke.append(dict(run=os.path.relpath(d, HERE), internal_checks="PASS", n_train_calls=int((cl.kind == "train").sum()),
                          remapped_seeds=bool((cl.kind == "train").any())))
    ok = all(r["status"] == "EXACT" for r in rows) and len(smoke) > 0
    out = dict(PASS=ok, equivalence=rows, smoke_runs_completed=smoke)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "logs", "validation.json"), "w"), indent=1)
    for r in rows:
        print({k: r.get(k) for k in ("config", "status", "n_tensor_mismatch", "max_body_absdiff", "n_decision_diff", "eval_max_absdiff")})
    print("smoke runs:", [s["run"] for s in smoke])
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
