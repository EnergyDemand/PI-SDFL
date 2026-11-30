"""
Offline patience-based early stopping on the recorded no-gate (always_accept) runs of
gate_components/. No training.

Validation score = mean client audit R2 (R2_macro, the same score the gate uses; per client
R2 = 1 - MSE/Var, i.e. a variance-normalised validation loss). Round 0 = warm start.
Stopping rule (causal): stop at the first round t without improvement for `patience`
consecutive rounds; deploy the best-scoring checkpoint among rounds 0..t (restore-best).
Check: patience=None must reproduce the best body of the always_accept run.

Usage: python es_replay.py <scenario>
"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REV, "gate_components"))
import dataclasses  # noqa: E402
import gate_core as E  # noqa: E402

PATIENCES = [3, 5, None]   # None = no patience (retrospective best checkpoint over 20 rounds)

def es_select(scores, patience):
    best, bi, wait = scores[0], 0, 0
    for t in range(1, len(scores)):
        if scores[t] > best: best, bi, wait = scores[t], t, 0
        else:
            wait += 1
            if patience is not None and wait >= patience: return t, bi
    return len(scores) - 1, bi

def main(scenario):
    ds = E.SCENARIOS[scenario][0]
    U, R, C = E.import_dataset(ds)
    out = []
    for seed in range(10):
        rd = E.run_dir(scenario, "always_accept", seed)
        rows = [json.loads(l) for l in open(os.path.join(rd, "rounds.jsonl"))]
        scores = [rows[0]["r2_best"]] + [r["R2_macro"] for r in rows]   # round0 = warm-start score
        cfg = U.make_config("final")
        cfg = dataclasses.replace(cfg, seeds=(seed,), **E.VARIANTS["always_accept"])
        splits, std, Xe, ye, Ie, I_probe, x_probe, _ = E.load_scenario(scenario, U, R, C, cfg)
        cache = {}
        for p in PATIENCES:
            stop, sel = es_select(scores, p)
            if sel not in cache:
                ck = torch.load(os.path.join(rd, "candidates", f"round_{sel:02d}.pt"), weights_only=False)
                body = ck["body"] if isinstance(ck, dict) and "body" in ck else ck
                cache[sel] = E.eval_body(ds, U, C, body, splits, std, cfg, seed, Xe, ye, Ie, I_probe, x_probe)
            ev = cache[sel]
            out.append(dict(scenario=scenario, seed=seed, patience="none" if p is None else p,
                            stop_round=stop, selected_round=sel, val_score=scores[sel], **ev))
        ref = json.load(open(os.path.join(rd, "eval.json")))["best"]
        nop = [o for o in out if o["seed"] == seed and o["patience"] == "none"][0]
        out[-1]["check_absdiff_R2_vs_best"] = abs(nop["R2"] - ref["R2"])
        out[-1]["check_absdiff_P2_vs_best"] = abs(nop["PVR_P2"] - ref["PVR_P2"])
        print(scenario, seed, [(o["patience"], o["stop_round"], o["selected_round"], round(o["R2"], 4), round(o["PVR_P2"], 4))
                               for o in out if o["seed"] == seed], "check dR2=%.2e dP2=%.2e" % (
                                   out[-1]["check_absdiff_R2_vs_best"], out[-1]["check_absdiff_P2_vs_best"]))
    os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "outputs", f"es_{scenario}.json"), "w"), indent=1, default=float)

if __name__ == "__main__":
    main(sys.argv[1])
