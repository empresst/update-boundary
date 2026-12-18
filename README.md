# Beyond the Update Boundary: Explanation Reproducibility in Clinical Time-Series Models

Code for the paper

> Fatema Ferdous Tamanna, K. M. Merajul Arefin, Md Abdul Masud.
> *Beyond the Update Boundary: Explanation Reproducibility in Clinical Time-Series Models.*
> AAAI 2027 Workshop AI4TS.

A two-stream ICU model (LSTM physiology encoder, treatment MLP, nonlinear fusion head) is updated
sequentially over three MIMIC-IV eras, either with the physiology encoder frozen (B, bounded) or
fully fine-tuned (C). The code measures how Integrated-Gradients attributions agree with the source
model and between seeds of the same update, across four shared learning rates (plus 10^-2 to check the top of the range), a fixed
training length, a modular tree model and an additive score-fusion model.

**No patient-level data are in this repository** (MIMIC-IV is available only to credentialed users;
see [Data](#data)). `results/` holds the paper's aggregate outputs (means, Spearman correlations,
AUROC; no patient identifiers or per-patient values).

## Contents

| Path | What it does |
|---|---|
| `utils/`, `models/` | Shared code: features and cohorts (`constants.py`, `data_utils.py`), training and evaluation helpers, `TwoStreamModel` |
| `script2_two_stream_model.py` | Source model (2008-13), cohorts per era (`eval_split.json`), update schedule |
| `script17_seed_floor.py` | Sequential updates, arms B and C, 5 seeds (42, 123, 7, 2024, 99); AUROC and non-inferiority contrasts |
| `script33_nn_explanation_stability.py` | Integrated Gradients (50 steps, zero baseline); agreement with the source and between seeds |
| `script33t_temporal_stability.py` | Same, per hour (temporal table) |
| `rate_selection.py` | Five-seed learning-rate selection |
| `script30_modular_xgboost_clean.py`, `script32_explanation_stability.py` (+ `script31_update_explanations.py`, imported) | Modular tree model and its TreeSHAP stability |
| `script33c_central_line_check.py`, `check_central_line_artifact.py` | Central-line ItemID check (attribution share; raw prevalence) |
| `reviewer_followup/` | Analyses added for the camera-ready version: intervals and top-channel agreement (`followup_compute.py`); all eras, fusion-head movement, gradient x input (`followup_checks.py`); fixed training length (`fixed_budget_experiment.py`); score-fusion model (`score_fusion_experiment.py`) |
| `mortality/constants_mortality.py` | Secondary target: identical to `utils/constants.py` except `BIOLOGICAL_LABEL = True` |
| `figures/fig_stability.tex` | Source of Figure 1 (values from `results/main/`) |
| `run_all.sh` | Runs everything in order |

## Where each result comes from

| Paper | Script | Output (saved copy in `results/`) |
|---|---|---|
| Figure 1; Tables 1-3 (attribution agreement at five shared rates) | `script17_seed_floor.py` with `S17_LR`, then `script33_nn_explanation_stability.py` | `nn_explanation_stability_lr*.json`, `seed_floor_lr*.json` (`main/`) |
| Table 4 (temporal) | `script33t_temporal_stability.py` | `nn_temporal_stability_lr*.json` (`main/`) |
| Rate selection on five seeds; single-seed sweep | `rate_selection.py`; `script17_seed_floor.py` without `S17_LR` | stdout; `seed_floor_bc_states.json` (`main/`) |
| Discrimination (AUROC, non-inferiority) | `script17_seed_floor.py` | `seed_floor_lr*.json` (`main/`) |
| Tree model | `script30_...`, `script32_...` (tuned rates and `S30_ETA=0.03`) | `modular_xgboost_clean*.json`, `explanation_stability*.json` (`main/`) |
| Table 5 (score-fusion model) | `reviewer_followup/score_fusion_experiment.py` | `scorefusion_*.json` (`reviewer_followup/`) |
| Fixed training length | `reviewer_followup/fixed_budget_experiment.py` | `fixedbudget_*.json` (`reviewer_followup/`) |
| Intervals, seed-pair ranges, top-channel agreement | `reviewer_followup/followup_compute.py` | `followup_results.json` (`reviewer_followup/`) |
| All eras, head movement, gradient x input | `reviewer_followup/followup_checks.py` | `followup_checks.json` (`reviewer_followup/`) |
| Central-line input | `script33c_central_line_check.py` | `nn_central_line_check.json` (`main/`) |
| In-hospital mortality | step 7 of `run_all.sh` | `results/mortality/` |

To print the rate-selection numbers from the saved results: `python rate_selection.py results/main`.

## Data

1. Get credentialed access to [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) on PhysioNet.
2. Build the audited cohort (vasopressor ItemIDs extended from 2017; stays without ICU input or
   procedure records removed) with the companion repository
   [empresst/DataAudit](https://github.com/empresst/DataAudit), which documents the extraction and audit.
3. Put `train_final_enriched.parquet`, `val_final_enriched.parquet` and `test_final_enriched.parquet`
   in `data/`.

**Cohort split.** `script2_two_stream_model.py` assigns stays to the adaptation and evaluation cohorts
of each era, but that assignment is not deterministic across runs (polars row order). The paper's
runs used one fixed assignment, passed as `PIN_SPLIT`. That file lists MIMIC-IV stay identifiers, so it
is not distributed here; credentialed MIMIC-IV users can request it from the corresponding author.
Without it, a rerun draws new cohorts and the numbers will differ slightly from the paper.

## Running

Python 3.12, CPU only (the paper's runs used no GPU).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
PIN_SPLIT=/path/to/pin_split_v2.json bash run_all.sh
```

Run from the repository root; every script expects `PYTHONPATH=.` (set by `run_all.sh`). The whole
pipeline takes many CPU hours; each step in `run_all.sh` can also be run on its own, and later steps
read the saved models of earlier ones (`nn_states_lr*.pt`). Settings are passed as environment
variables (`S17_LR`, `S17_SUFFIX`, `S33_SUFFIX`, `S30_ETA`, ...), described at the top of each script.

Reproducibility: a rerun of the early-stopping protocol reproduced AUROC within 0.003 and seed
agreement within 0.03 at the three smaller rates; at 3e-3 the bounded arm's values varied more (see
the paper's Limitations).

## Citation

```bibtex
@inproceedings{tamanna2027beyond,
  title     = {Beyond the Update Boundary: Explanation Reproducibility in Clinical Time-Series Models},
  author    = {Tamanna, Fatema Ferdous and Arefin, K. M. Merajul and Masud, Md Abdul},
  booktitle = {AAAI 2027 Workshop AI4TS},
  year      = {2027}
}
```

## License

MIT (see `LICENSE`). MIMIC-IV data are subject to the PhysioNet Credentialed Health Data Use Agreement.
