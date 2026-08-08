#!/usr/bin/env bash
# Runs the full offline pipeline end-to-end: synthetic data -> EDA ->
# train/tune/calibrate 4 models -> SHAP explainability -> portfolio scoring.
# After this completes, `uvicorn api.main:app` and `streamlit run
# dashboard/app.py` will have everything they need.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> [1/4] Generating synthetic loan portfolio..."
python -m src.data_generation

echo "==> [2/4] Running exploratory data analysis (IV table, correlations, risk heatmap)..."
python -m src.eda

echo "==> [3/4] Training, tuning, calibrating, and comparing all 4 models (this is the slow step)..."
python -m src.train

echo "==> [4/4] Scoring the full portfolio and generating dashboard artifacts..."
python -m src.generate_scoring_report

echo ""
echo "Pipeline complete. Next steps:"
echo "  uvicorn api.main:app --reload --port 8000     # API on http://localhost:8000/docs"
echo "  streamlit run dashboard/app.py                 # Dashboard on http://localhost:8501"
