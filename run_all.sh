#!/usr/bin/env bash
# Runs every analysis in the paper, in order, from the repository root.
#
# Needs: data/{train,val,test}_final_enriched.parquet (see README, "Data").
# Optional environment variables:
#   PY             Python interpreter (default: python)
#   PIN_SPLIT      path to the pinned cohort file used in the paper (see README); without it
#                  script2 draws new cohorts and the numbers will differ slightly
#   MIMIC_ICU_DIR  raw MIMIC-IV 3.1 icu/ directory, only for check_central_line_artifact.py
#   SKIP_MORTALITY=1  skip the secondary in-hospital mortality target
#
# Each step writes its log to logs/<step>.log and its outputs to the repository root
# (reviewer_followup/ for the follow-up analyses). The paper's own outputs are in results/.
# Total CPU time is many hours; the steps can also be run one at a time.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export PYTHONPATH=. PYTHONUNBUFFERED=1 NI_MARGIN=0.015
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-10} MKL_NUM_THREADS=${MKL_NUM_THREADS:-10} XGB_NTHREAD=${XGB_NTHREAD:-10}
PIN=${PIN_SPLIT:+PIN_SPLIT=$(realpath "$PIN_SPLIT")}
mkdir -p logs

run () {  # step-name, then env assignments and the command
  local name=$1; shift
  echo "$(date +%T) $name"
  env "$@" > "logs/$name.log" 2>&1 || { echo "FAILED: $name (see logs/$name.log)"; exit 1; }
}

# 1. Source model (2008-13), cohorts (eval_split.json) and the three sequential update eras
run script2 FORCE_ADAPT=1 $PIN $PY script2_two_stream_model.py

# 2. Protocol with a single-seed learning-rate sweep per arm (selects B 3e-3, C 3e-4)
run script17_sweep S17_ARMS=B,C S17_SUFFIX=_bc_states S17_SAVE_STATES=1 $PY script17_seed_floor.py

# 3. Five learning rates shared by both arms: updates (5 seeds), Integrated Gradients stability,
#    temporal stability (Fig. 1, Tables 1-4)
for spec in 0.0001:1e-4 0.0003:3e-4 0.001:1e-3 0.003:3e-3 0.01:1e-2; do
  lr=${spec%%:*}; tag=${spec##*:}
  run "script17_lr$tag"  S17_ARMS=B,C S17_LR=$lr S17_SUFFIX=_lr$tag S17_SAVE_STATES=1 $PY script17_seed_floor.py
  run "script33_lr$tag"  S33_SUFFIX=_lr$tag $PY script33_nn_explanation_stability.py
  run "script33t_lr$tag" S33_SUFFIX=_lr$tag $PY script33t_temporal_stability.py
done
run rate_selection $PY rate_selection.py .

# 4. Central-line treatment input: attribution share (needs step 3); raw prevalence (needs raw MIMIC-IV)
run script33c $PY script33c_central_line_check.py
if [ -n "${MIMIC_ICU_DIR:-}" ]; then
  run central_line_raw MIMIC_ICU_DIR="$MIMIC_ICU_DIR" $PY check_central_line_artifact.py
fi

# 5. Modular tree model: tuned booster rates (B 0.003, C 0.1) and the shared rate 0.03
run script30          $PY script30_modular_xgboost_clean.py
run script30_eta0.03  S30_ETA=0.03 S30_ARMS=B_xgb,C_xgb S30_SUFFIX=_eta0.03 $PY script30_modular_xgboost_clean.py
run script32          $PY script32_explanation_stability.py
run script32_eta0.03  S31_SUFFIX=_eta0.03 $PY script32_explanation_stability.py

# 6. Follow-up analyses (use the saved models from step 3)
run followup_compute $PY reviewer_followup/followup_compute.py        # intervals, top-channel agreement
run followup_checks  $PY reviewer_followup/followup_checks.py         # all eras, head movement, gradient x input
run fixed_budget     $PY reviewer_followup/fixed_budget_experiment.py # fixed training length
run score_fusion     $PY reviewer_followup/score_fusion_experiment.py # additive score-fusion model

# 7. Secondary target, in-hospital mortality: same code, BIOLOGICAL_LABEL = True, in a separate copy
if [ "${SKIP_MORTALITY:-0}" != "1" ]; then
  M=mortality_run
  rm -rf "$M"; mkdir -p "$M/logs"
  cp -r utils models ./*.py "$M/"
  cp mortality/constants_mortality.py "$M/utils/constants.py"
  ln -s "$(realpath data)" "$M/data"
  (
    cd "$M"
    run script2        FORCE_ADAPT=1 $PIN $PY script2_two_stream_model.py
    run script17_sweep S17_ARMS=B,C S17_SUFFIX=_bc_states S17_SAVE_STATES=1 $PY script17_seed_floor.py
    run script33       $PY script33_nn_explanation_stability.py
    run script30       $PY script30_modular_xgboost_clean.py
    run script32       $PY script32_explanation_stability.py
  )
fi
echo "$(date +%T) all done"
