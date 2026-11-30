"""
Shared helpers for the probe evaluation: rebuild the evaluated model of every saved
run of the main experiments (results/), using the code in src_elect / src_wind / src_nlr.

Each dataset must run in its own process (module names differ, but module-level state
such as _EVAL_MODE lives in the dataset utility modules).
"""
import os
import sys
import json
import importlib

import numpy as np
import torch

OUT_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.environ.get("PI_SDFL_ROOT", os.path.dirname(os.path.dirname(OUT_ROOT)))

# dataset -> (src dir, utils module, results dir)
DATASETS = {
    "pem":  ("src_elect", "experiment_utils",      "results/pem/final"),
    "nlr":  ("src_nlr",   "experiment_utils_nlr",  "results/nlr/clean"),
    "wind": ("src_wind",  "experiment_utils_wind", "results/wind/clean"),
}

# method -> (uses hard guard, saved body that is evaluated)
# As in the use_pi / global_eval_model(...) lines of each runner.
METHODS = {
    "PI-SDFL-full":            (True,  "best_body.pt"),
    "PI-SDFL-no-anchor":       (True,  "best_body.pt"),
    "PI-SDFL-no-gate":         (True,  "best_body.pt"),
    "PI-SDFL-no-mono":         (True,  "best_body.pt"),
    "PI-SDFL-no-warmstart":    (True,  "best_body.pt"),
    "PI-SDFL-no-gate-no-mono": (True,  "best_body.pt"),
    "PI-Vanilla-Sequential":   (True,  "final_body.pt"),
    "Frozen-Reference":        (True,  "final_body.pt"),
    "Vanilla-Sequential":      (False, "final_body.pt"),
    "CWC":                     (False, "final_body.pt"),
    "FedAvg":                  (False, "final_body.pt"),
    "Centralized":             (False, "final_body.pt"),
}


def load_dataset(name: str):
    """Import the dataset utility module for `name` and load data + the gate probe."""
    src, util_name, res = DATASETS[name]
    sys.path.insert(0, os.path.join(PROJECT, src))
    U = importlib.import_module(util_name)
    C = U.C
    cfg = U.make_config("final")
    if name == "pem":
        splits, std, Xe, ye, Ie = U.load_data(cfg, eval_file="global_test.csv", split_seed=0)
        I_probe, x_probe = C.build_probe_grid(std, U.DEVICE)
    else:
        splits, std, Xe, ye, Ie = U.load_data(cfg)
        I_probe, x_probe = U.load_probe(U.DEVICE)
    return dict(U=U, C=C, cfg=cfg, splits=splits, std=std,
                Xe=Xe, ye=ye, Ie=Ie, I_probe=I_probe, x_probe=x_probe,
                res_dir=os.path.join(PROJECT, res))


def list_runs(D):
    """Yield (method, seed, body_path, use_pi, run_dir) for every saved checkpoint."""
    for method, (use_pi, body_file) in METHODS.items():
        mdir = os.path.join(D["res_dir"], method)
        if not os.path.isdir(mdir):
            continue
        for sd in sorted(os.listdir(mdir)):
            if not sd.startswith("seed_"):
                continue
            bp = os.path.join(mdir, sd, body_file)
            if os.path.exists(bp):
                yield method, int(sd[5:]), bp, use_pi, os.path.join(mdir, sd)


def rebuild_eval_model(D, body_path, seed, use_pi):
    """Same protocol as the main experiments: frozen body + pooled head fitted on all calibration data."""
    U = D["U"]
    body = torch.load(body_path, map_location=U.DEVICE, weights_only=False)
    return U.global_eval_model(body, D["splits"], D["std"], D["cfg"], seed, use_pi), body


def physics_on_probe(D, model, I_probe, x_probe):
    """PVR / ViolMag / neg_rate on an arbitrary probe, via physics_metrics()."""
    U, C = D["U"], D["C"]
    return C.physics_metrics(model, I_probe, x_probe, D["std"], U.DEVICE)
