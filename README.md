# Credit Risk Modeling Pipeline — *Give Me Some Credit*

This repository contains a complete, reproducible **credit risk modeling** workflow on the Kaggle **Give Me Some Credit** dataset. The pipeline performs EDA, preprocessing, model training (Logistic Regression, Decision Tree, Random Forest, XGBoost), robust evaluation (ROC/PR plots, confusion matrices, threshold tuning), and a **scorecard** that maps model predictions to business-friendly **scores**.

> **Privacy-friendly CLI** — The console output prints **relative paths only** (e.g., `reports/figures/...`) so you can safely share logs without exposing your machine name or absolute directories.

---

## 1) Dataset

- **Source**: Kaggle — *Give Me Some Credit*  
- **Target**: `SeriousDlqin2yrs` (binary: 1 = default, 0 = non-default)  
- **Typical columns**: `age`, `DebtRatio`, `MonthlyIncome`, delinquency counts, utilization, etc.

**Kaggle link:** https://www.kaggle.com/datasets/brycecf/give-me-some-credit-dataset

---

## 2) Project Structure

```
.
├─ data/
│  ├─ raw/                 # put raw CSV here (e.g., cs-training.csv)
│  └─ processed/           # scores & other derived artifacts
├─ reports/
│  ├─ figures/             # plots (ROC/PR/confusion/histograms/heatmaps)
│  └─ tables/              # CSV tables (metrics, IV, scorecard points, etc.)
├─ artifacts/
│  ├─ models/              # trained models (.joblib)
│  ├─ preprocessing/       # fitted preprocessor (.joblib)
│  └─ binning/             # WOE/IV binning tables + scorecard definition
├─ src/                    # pipeline code
└─ main.py                 # run this
```

---

## 3) Quick Start

1. **Place data** at `data/raw/cs-training.csv`.  
2. **Install** requirements:  
   ```bash
   pip install -r requirements.txt
   ```
3. **Set the target column** in `src/config.py` (default is `SeriousDlqin2yrs` / `default`).  
4. **Run**:
   ```bash
   python main.py
   ```

The script will print a neat, shareable summary and write outputs under `reports/`, `artifacts/`, and `data/processed/`.

---

## 4) Methodology

### 4.1 EDA
- Basic dataset overview, missingness, target distribution plot.
- Numeric summaries and histograms (top 40 variables), correlation heatmap.
- A few intuitive relationship checks (e.g., DebtRatio vs MonthlyIncome, default rates by age/income slices).  
**Outputs** → `reports/figures/` (e.g., `histo_*.png`, `correlation_heatmap.png`, `target_distribution.png`) and `reports/tables/`.

### 4.2 Preprocessing
- **Numeric**: median imputation + standard scaling.  
- **Categorical**: OHE with `handle_unknown="ignore"` (none in this dataset by default).  
- ID-like columns (e.g., `Unnamed: 0`, `id`) are dropped before modeling.

### 4.3 Splitting
- Stratified **train/val/test** split with seeds from `src/config.py`:
  - `TEST_SIZE = 0.2`, `VAL_SIZE = 0.2` (of the train set), `RANDOM_STATE = 42`.

### 4.4 Models
- **Logistic Regression** (`class_weight="balanced"`).
- **Decision Tree**, **Random Forest**, **XGBoost** (with `scale_pos_weight` auto-computed from class imbalance).

### 4.5 Threshold Selection
- We select a probability cutoff via the **Youden J** statistic on the ROC curve (maximizes TPR − FPR).  
  This gives a fair trade-off between sensitivity and specificity; feel free to adjust for business costs.

### 4.6 Evaluation
- **Metrics**: ROC AUC, F1, Precision, Recall, Accuracy (validation & test).  
- **Plots**: ROC, PR, confusion matrices (raw & normalized).  
**Outputs** → `reports/tables/metrics_summary.csv` + plots under `reports/figures/`.

### 4.7 Scorecard (PDO Scaling)
- Numeric features are **WOE-binned** and a logistic model is fit on WOE features.
- Scores are scaled using:
  - **PDO = 20**, **Base Score = 600**, **Base Odds = 50** (odds 50:1 → score 600).
- Customer-level outputs:
  - `score` (higher = lower risk), `prob_default` (PD).  
**Outputs** → `artifacts/binning/` (binning, IV, scorecard definition) and `data/processed/scores.csv`.

---

## 5) Results (from your run)

**Validation & Test Metrics** — *Youden-optimized thresholds used per model*

| Model (split)       | ROC AUC | Threshold |   F1   | Precision | Recall | Accuracy |
|---------------------|:------:|:---------:|:------:|:---------:|:------:|:--------:|
| Logistic (val)      | 0.7886 |  0.4961   | 0.2720 |  0.1708   | 0.6671 |  0.7614  |
| Logistic (test)     | 0.8017 |  0.5097   | 0.2946 |  0.1903   | 0.6524 |  0.7912  |
| DecisionTree (val)  | 0.8447 |  0.5665   | 0.3138 |  0.1978   | 0.7594 |  0.7780  |
| DecisionTree (test) | 0.8499 |  0.5665   | 0.3175 |  0.1992   | 0.7825 |  0.7752  |
| RandomForest (val)  | 0.8413 |  0.0475   | 0.2882 |  0.1759   | 0.7968 |  0.7369  |
| RandomForest (test) | 0.8444 |  0.0725   | 0.3333 |  0.2161   | 0.7277 |  0.8054  |
| XGBoost (val)       | 0.8595 |  0.4471   | 0.3213 |  0.2019   | 0.7862 |  0.7780  |
| XGBoost (test)      | 0.8655 |  0.4356   | 0.3208 |  0.1997   | 0.8145 |  0.7695  |

**Takeaways**
- **XGBoost** delivers the highest **AUC** on the test set (~**0.866**), with strong recall.
- **RandomForest** shows the best **accuracy** (~**0.805**), at a slightly higher threshold.
- **Logistic** is competitive and more interpretable; it’s a solid baseline.

### Feature Importance (high-level)
- **Delinquency counts** and **utilization** dominate across trees/boosters:
  - `RevolvingUtilizationOfUnsecuredLines`, `NumberOfTimes90DaysLate`, 
    `NumberOfTime30-59DaysPastDueNotWorse`, `NumberOfTime60-89DaysPastDueNotWorse`.
- **DebtRatio**, **MonthlyIncome**, **age** also contribute (esp. in RandomForest).  
See detailed CSVs under `reports/tables/feature_importance_*.csv`.

### Example Scores (head)
Saved at `data/processed/scores.csv`:
```
Unnamed: 0,score,prob_default
1,514.6271,0.2782
2,523.9717,0.2180
3,553.2205,0.0919
4,580.0708,0.0384
5,537.2432,0.1497
```

---

## 6) Outputs (where to look)

- **Tables** → `reports/tables/`
  - `metrics_summary.csv` — all metrics
  - `numeric_describe.csv`, `target_distribution.csv`
  - `feature_importance_*.csv`, `glm_summary.txt`
  - `scorecard_points.csv`, `iv_overview.csv`, `run_manifest.csv` (all produced files + sizes)
- **Figures** → `reports/figures/`
  - `roc_*.png`, `pr_*.png`, `cm_*.png`, `cm_norm_*.png`
  - `histo_*.png`, `correlation_heatmap.png`, `target_distribution.png`
- **Models** → `artifacts/models/` (`*.joblib`)
- **Preprocessor** → `artifacts/preprocessing/preprocessor.joblib`
- **Scorecard definition** → `artifacts/binning/scorecard_definition.json`
- **Customer scores** → `data/processed/scores.csv`

> You can embed key figures into this README by adding relative links, e.g. `![ROC — XGBoost](reports/figures/roc_XGBoost(test).png)`.

---

## 7) Configuration & Reproducibility

- Central settings in `src/config.py` (paths, target name, random seed, scorecard scaling, etc.).
- Deterministic splits with `RANDOM_STATE = 42`.
- Python packages pinned via `requirements.txt`.

**Re-run**: place your CSV under `data/raw/`, ensure `TARGET` is correct in `src/config.py`, and run `python main.py`.

---

## 8) Next Steps

- Business-aligned **thresholding** (optimize for cost of false positives/negatives).  
- **Calibration** (e.g., isotonic/Platt) if probability estimates must be well-calibrated.  
- **Reject inference** / **survivorship bias** checks for production contexts.  
- **Fairness** & **stability** analyses (drift, population stability index).  
- Add **SHAP** analyses for local/global interpretability.

---

**Dataset**: https://www.kaggle.com/datasets/brycecf/give-me-some-credit-dataset
