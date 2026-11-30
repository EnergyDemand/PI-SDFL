"""
Export the anchor-experiment heterogeneity datasets (H0, H2) to CSV.
Uses generate_controlled_pem.generate_site with the site specifications of anchor_core
(site_specs). Checks that (1) generation is deterministic and (2) the specifications equal
those recorded in the run meta.json files. Writes data_export/<scenario>/client{k}_data.csv
and specs.json.
"""
import importlib, json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anchor_core as AC  # noqa: E402  (importing does not start runs)
sys.path.insert(0, os.path.join(AC.GC.PROJECT, "src_elect"))
G = importlib.import_module("generate_controlled_pem")
for scn in ("pem_h0", "pem_h2"):
    specs = AC.site_specs(scn)
    meta = json.load(open(os.path.join(HERE, "runs", scn, "full", "seed_000", "meta.json")))
    assert meta["scenario_diag"]["sites"] == specs, scn
    out = os.path.join(HERE, "data_export", scn); os.makedirs(out, exist_ok=True)
    for k, s in enumerate(specs, 1):
        a, b = G.generate_site(**s), G.generate_site(**s)
        assert a.equals(b), (scn, k)
        a.to_csv(os.path.join(out, f"client{k}_data.csv"), index=False)
        print(scn, k, len(a), round(a.iloc[:, 0].min(), 1), round(a.iloc[:, 0].max(), 1), list(a.columns)[:4])
    json.dump(specs, open(os.path.join(out, "specs.json"), "w"), indent=1)
print("ok")
