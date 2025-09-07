# Credit Risk Modeling Pipeline

## Quick start
1) Put your CSV at `data/raw/credit.csv` (changeable in `src/config.py`).
2) Set your **target column** in `src/config.py` → `TARGET`.
3) Install: `pip install -r requirements.txt`
4) Run: `python main.py`

## Outputs
- Metrics tables → `reports/tables/metrics_summary.csv`
- Figures (ROC, PR, confusion, importance) → `reports/figures/`
- Trained models → `artifacts/models/`
- Scorecard points & customer scores → `reports/tables/scorecard_points.csv`, `data/processed/scores.csv`
