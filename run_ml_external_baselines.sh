#!/usr/bin/env bash
set -euo pipefail

cd ~/parallel-multi-surrogate-opt
source .venv/bin/activate

HIGGS_DIR="/work/pi_mrobson_smith_edu/moumer_smith_edu/kagglehub-cache/datasets/erikbiswas/higgs-uci-dataset/versions/1"

mkdir -p logs/ml_external_baselines

echo "START: $(date)"

python -u baselines/run_optuna_baseline.py \
  --benchmark logistic_regression_expanded \
  --seed 42 \
  --dataset higgs \
  --data-dir "$HIGGS_DIR" \
  --canonical-run-dir results/fall_2026_checkpoint/gp_rf/logistic_regression_expanded_seed42 \
  2>&1 | tee logs/ml_external_baselines/optuna_logreg.log

python -u baselines/run_botorch_baseline.py \
  --benchmark logistic_regression_expanded \
  --seed 42 \
  --dataset higgs \
  --data-dir "$HIGGS_DIR" \
  --canonical-run-dir results/fall_2026_checkpoint/gp_rf/logistic_regression_expanded_seed42 \
  2>&1 | tee logs/ml_external_baselines/botorch_logreg.log

python -u baselines/run_optuna_baseline.py \
  --benchmark random_forest_expanded \
  --seed 42 \
  --dataset higgs \
  --data-dir "$HIGGS_DIR" \
  --canonical-run-dir results/fall_2026_checkpoint/gp_rf/random_forest_expanded_seed42 \
  2>&1 | tee logs/ml_external_baselines/optuna_rf.log

python -u baselines/run_botorch_baseline.py \
  --benchmark random_forest_expanded \
  --seed 42 \
  --dataset higgs \
  --data-dir "$HIGGS_DIR" \
  --canonical-run-dir results/fall_2026_checkpoint/gp_rf/random_forest_expanded_seed42 \
  2>&1 | tee logs/ml_external_baselines/botorch_rf.log

python -u baselines/run_optuna_baseline.py \
  --benchmark xgboost_expanded \
  --seed 42 \
  --dataset higgs \
  --data-dir "$HIGGS_DIR" \
  --canonical-run-dir results/fall_2026_checkpoint/gp_rf/xgboost_expanded_seed42 \
  2>&1 | tee logs/ml_external_baselines/optuna_xgb.log

python -u baselines/run_botorch_baseline.py \
  --benchmark xgboost_expanded \
  --seed 42 \
  --dataset higgs \
  --data-dir "$HIGGS_DIR" \
  --canonical-run-dir results/fall_2026_checkpoint/gp_rf/xgboost_expanded_seed42 \
  2>&1 | tee logs/ml_external_baselines/botorch_xgb.log

echo "ALL SIX COMPLETED SUCCESSFULLY: $(date)"
