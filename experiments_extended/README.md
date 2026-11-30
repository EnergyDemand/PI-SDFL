# Extended experiments

Scripts for the robustness and sensitivity analyses of PI-SDFL: independent physics
probes, gate components, gate thresholds, gate-probe design, operating shift, anchor
regularization, physics forgetting, client-level deployment, and client order / ring
size / participation.

All experiments run the PI-SDFL training code in `src_elect/`, `src_wind/` and
`src_nlr/` unchanged. Changes (thresholds, probes, client order, data partitions,
corruption schedules) are applied in memory by wrapping functions of those modules,
and every saved model is evaluated with the same protocol as the main experiments.

## Requirements

1. Install the packages in `requirements.txt` (repository root).
2. Prepare the datasets as described in the main `README.md`.
3. Run the main experiments, so that `results/` holds the runs of all methods
   (needed by `probe_evaluation`, `client_deployment`, `physics_forgetting` and
   `anchor/anchor_drift_clean.py`).

Each `run_*.py` script accepts `--workers N` (parallel processes), `--seeds ...`
and `--dry-run` (list the jobs only). Finished runs are skipped when a script is
restarted. Runs are written to `<experiment>/runs/`, tables and figures to
`<experiment>/outputs/`. Results may differ slightly across hardware and software
versions.

## Order of execution

Some experiments reuse the runs or probes of others. Run them in this order
(commands from the repository root):

| Step | Command | Content |
|---|---|---|
| 1 | `python experiments_extended/probe_evaluation/step0_reproduce.py pem` (and `nlr`, `wind`) | Reproduce the reported R² / PVR from the saved checkpoints |
| 2 | `python experiments_extended/probe_evaluation/step1_probe_eval.py pem` (and `nlr`, `wind`) | Build the independent probes and evaluate all saved models |
| 3 | `python experiments_extended/probe_evaluation/step1b_unique_contexts.py pem` (and `nlr`, `wind`) | Evaluation on de-duplicated held-out contexts |
| 4 | `python experiments_extended/probe_evaluation/step2_summarize.py` | Probe-evaluation tables |
| 5 | `python experiments_extended/gate_components/run_gate_components.py` | Full gate vs accuracy-only, physics-only and no gate |
| 6 | `python experiments_extended/physics_forgetting/run_physics_forgetting.py` | Per-round trajectories and physics forgetting |
| 7 | `python experiments_extended/gate_thresholds/run_thresholds.py` | Threshold retraining and offline threshold grid |
| 8 | `python experiments_extended/probe_sensitivity/run_probe_sensitivity.py` | Gate-probe size and sampling design |
| 9 | `python experiments_extended/operating_shift/run_shift.py` | Valid operating shift vs shift + corruption |
| 10 | `python experiments_extended/validation_stopping/es_replay.py <scenario>`, then `es_replay_shift.py` and `analyze_validation_stopping.py` | Validation-based selection and early stopping vs the gate |
| 11 | `python experiments_extended/anchor/run_anchor.py` | Anchor levels under heterogeneity and corruption; parameter drift |
| 12 | `python experiments_extended/order_and_scale/run_order_scale.py --validate`, then `run_order_scale.py` | Client order, warm-start client, ring size, participation, randomized traversal, communication |
| 13 | `python experiments_extended/client_deployment/run_client_deployment.py` | Each client's own head vs the pooled-head benchmark |

Scenarios of step 10: `pem_clean pem_f025 pem_f035 pem_f050 wind_clean nlr_clean`.

## Folders

| Folder | Main scripts |
|---|---|
| `common/` | `job_runner.py` (parallel runs), `plot_style.py` (figure style) |
| `probe_evaluation/` | `probe_common.py`, `step0`–`step2` scripts; probes are written to `outputs/probes_<dataset>/` |
| `gate_components/` | `gate_core.py` (shared run, record and evaluation code), `analyze_gate_components.py` |
| `gate_thresholds/` | `threshold_core.py`, `threshold_replay.py`, `analyze_thresholds.py` |
| `probe_sensitivity/` | `probe_sensitivity_core.py`, `probe_replay.py`, `analyze_probe_sensitivity.py` |
| `operating_shift/` | `shift_core.py`, `analyze_shift.py` |
| `validation_stopping/` | `es_replay.py`, `es_replay_shift.py`, `analyze_validation_stopping.py` |
| `anchor/` | `anchor_core.py`, `analyze_anchor.py`, `anchor_drift_clean.py`, `export_heterogeneity_data.py` |
| `physics_forgetting/` | `eval_trajectories.py`, `baseline_trajectories.py`, `analyze_physics_forgetting.py` |
| `order_and_scale/` | `order_core.py`, `random_order.py`, `validate_order_core.py`, `analyze_order_scale.py`, `analyze_random_order.py` |
| `client_deployment/` | `client_eval.py`, `analyze_client_deployment.py` |

## Notes

- Ring sizes K = 8 and 16 for PEM and wind are formed by splitting each client into
  disjoint random parts; for NLR, nodes are groups of the separate experimental runs
  of each client (K = 8 and 20). These are simulated rings within one process, not
  independent sites.
- Communication volume is computed from the exact parameter counts; compute time is
  measured. No network transfer is measured.
- `order_and_scale/validate_order_core.py` and `random_order.py VALIDATE` check that
  the default configuration reproduces the gate_components / operating_shift runs
  exactly (bodies, decisions and evaluation).
