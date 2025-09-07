import os, textwrap, json, pathlib

ROOT = "credit_risk_project"
FILES = {}

def add(path, content):
    FILES[path] = textwrap.dedent(content).lstrip("\n")

# ---------- files ----------
add("requirements.txt", """
pandas
numpy
scikit-learn
xgboost
statsmodels
imbalanced-learn
matplotlib
seaborn
joblib
""")

add(".gitignore", """
__pycache__/
.ipynb_checkpoints/
.env
artifacts/
logs/
*.pyc
data/processed/
reports/figures/
reports/tables/
""")

add("README.md", """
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
""")

add("main.py", r'''
from src.pipeline import run_all

if __name__ == "__main__":
    run_all()
''')

add("src/__init__.py", "")

add("src/config.py", r'''
from pathlib import Path

# --- paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS = PROJECT_ROOT / "artifacts"
ARTIF_MODELS = ARTIFACTS / "models"
ARTIF_PREP = ARTIFACTS / "preprocessing"
ARTIF_BINNING = ARTIFACTS / "binning"
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
LOGS = PROJECT_ROOT / "logs"

# --- data ---
RAW_CSV = DATA_RAW / "credit.csv"   # <-- veri dosyanın adı
TARGET = "default"                  # <-- hedef kolonu BURAYA yaz (örn. default_payment_next_month / SeriousDlqin2yrs / loan_default)

# id benzeri kolon adları
ID_CANDIDATES = ["id","ID","customer_id","client_id","loan_id","member_id"]

# --- ML / CV ---
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2  # eğitim seti içinden ayrılır
N_SPLITS = 5

# --- class imbalance options ---
USE_UNDERSAMPLE = False
MINORITY_LABEL = 1
SCALE_POS_WEIGHT = None  # XGB için; otomatik hesaplanabilir

# --- scorecard scaling (PDO) ---
PDO = 20
BASE_ODDS = 50
BASE_SCORE = 600

# --- WOE binning ---
NUM_BINS = 5
MIN_BIN_PCT = 0.05
EPS = 1e-6

# --- plotting ---
FIG_DPI = 130

# --- feature lists (opsiyonel sabitleme) ---
FIXED_CATEGORICAL = []
FIXED_NUMERIC = []
''')

add("src/utils/__init__.py", "")

add("src/utils/io.py", r'''
from __future__ import annotations
import pandas as pd
from pathlib import Path
import joblib

def ensure_dirs(*paths: Path):
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)

def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

def write_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

def save_obj(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)

def load_obj(path: Path):
    return joblib.load(path)
''')

add("src/utils/plots.py", r'''
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
from pathlib import Path

def save_figure(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()

def plot_confusion(y_true, y_pred, path: Path, normalize=None):
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, normalize=normalize, ax=ax)
    ax.set_title("Confusion Matrix" + (f" (normalize={normalize})" if normalize else ""))
    save_figure(path)

def plot_roc(y_true, y_score, estimator_name: str, path: Path):
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_true, y_score, name=estimator_name, ax=ax)
    ax.plot([0,1],[0,1],'--', linewidth=1)
    ax.set_title(f"ROC — {estimator_name}")
    save_figure(path)

def plot_pr(y_true, y_score, estimator_name: str, path: Path):
    fig, ax = plt.subplots()
    PrecisionRecallDisplay.from_predictions(y_true, y_score, name=estimator_name, ax=ax)
    ax.set_title(f"Precision–Recall — {estimator_name}")
    save_figure(path)
''')

add("src/preprocess.py", r'''
from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from typing import Tuple, List
from . import config

def detect_feature_types(df: pd.DataFrame, target: str) -> Tuple[List[str], List[str]]:
    cat_fixed = list(config.FIXED_CATEGORICAL)
    num_fixed = list(config.FIXED_NUMERIC)

    cols = [c for c in df.columns if c != target]
    if num_fixed or cat_fixed:
        num_cols = [c for c in cols if c in num_fixed]
        cat_cols = [c for c in cols if c in cat_fixed]
        others = [c for c in cols if c not in num_fixed+cat_fixed]
        for c in others:
            if pd.api.types.is_numeric_dtype(df[c]):
                num_cols.append(c)
            else:
                cat_cols.append(c)
    else:
        num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
        cat_cols = [c for c in cols if c not in num_cols]

    id_like = set([c for c in df.columns for cand in config.ID_CANDIDATES if c.lower()==cand.lower()])
    num_cols = [c for c in num_cols if c not in id_like]
    cat_cols = [c for c in cat_cols if c not in id_like]

    return num_cols, cat_cols

def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols)
        ],
        remainder="drop"
    )
    return pre
''')

add("src/eda.py", r'''
from __future__ import annotations
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from . import config
from .utils.io import write_csv
from .utils.plots import save_figure

def eda_all(df: pd.DataFrame):
    FIG = config.FIGURES; TAB = config.TABLES
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)

    # overview
    overview = pd.DataFrame({
        "n_rows":[len(df)],
        "n_cols":[df.shape[1]],
        "target":[config.TARGET],
        "missing_total":[df.isna().sum().sum()],
        "missing_pct":[df.isna().sum().sum()/(df.size)]
    })
    write_csv(overview, TAB/"dataset_overview.csv")

    # target distribution
    if config.TARGET in df.columns:
        tgt = df[config.TARGET].value_counts(dropna=False, normalize=False).rename("count")
        tgt_pct = df[config.TARGET].value_counts(dropna=False, normalize=True).rename("ratio")
        target_tbl = pd.concat([tgt, tgt_pct], axis=1)
        write_csv(target_tbl.reset_index(names="target"), TAB/"target_distribution.csv")

        plt.figure()
        target_tbl["ratio"].plot(kind="bar")
        plt.title("Target distribution")
        save_figure(FIG/"target_distribution.png")

    # numeric summary
    num_df = df.select_dtypes(include=[np.number]).drop(columns=[config.TARGET], errors="ignore")
    if not num_df.empty:
        write_csv(num_df.describe().T.reset_index(names="feature"), TAB/"numeric_describe.csv")

        for c in num_df.columns[:40]:
            plt.figure()
            sns.histplot(num_df[c].dropna(), bins=40, kde=False)
            plt.title(f"{c} — histogram")
            save_figure(FIG/f"histo_{c}.png")

        corr = num_df.corr(numeric_only=True)
        plt.figure(figsize=(9,7))
        sns.heatmap(corr, cmap="coolwarm", center=0)
        plt.title("Correlation heatmap (numeric)")
        save_figure(FIG/"correlation_heatmap.png")

    # categorical summary
    cat_df = df.select_dtypes(exclude=[np.number]).drop(columns=[config.TARGET], errors="ignore")
    for c in cat_df.columns[:40]:
        vc = cat_df[c].value_counts(dropna=False).head(20)
        plt.figure()
        sns.barplot(x=vc.index.astype(str), y=vc.values)
        plt.xticks(rotation=75, ha="right")
        plt.title(f"{c} — top categories")
        save_figure(FIG/f"bar_{c}.png")
''')

add("src/models/__init__.py", "")

add("src/models/train_classical.py", r'''
from __future__ import annotations
import pandas as pd
from sklearn.linear_model import LogisticRegression
import statsmodels.api as sm
from pathlib import Path

def train_sklearn_logit(X_tr, y_tr):
    model = LogisticRegression(max_iter=200, class_weight="balanced", solver="lbfgs")
    model.fit(X_tr, y_tr)
    return model

def train_glm_binomial(X_tr, y_tr, feature_names, out_txt: Path):
    Xc = sm.add_constant(pd.DataFrame(X_tr, columns=feature_names))
    glm = sm.GLM(y_tr, Xc, family=sm.families.Binomial())
    res = glm.fit()
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(str(res.summary()))
    return res
''')

add("src/models/train_trees.py", r'''
from __future__ import annotations
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from .. import config

def train_tree_models(X_tr, y_tr):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.RANDOM_STATE)

    dt = DecisionTreeClassifier(random_state=config.RANDOM_STATE, class_weight="balanced")
    dt_grid = {"max_depth":[3,5,7,9], "min_samples_split":[2,10,50]}
    dt_cv = GridSearchCV(dt, dt_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    dt_cv.fit(X_tr, y_tr)
    best_dt = dt_cv.best_estimator_

    rf = RandomForestClassifier(
        n_estimators=400, random_state=config.RANDOM_STATE, class_weight="balanced_subsample",
        max_depth=None, n_jobs=-1
    )
    rf.fit(X_tr, y_tr)

    if config.SCALE_POS_WEIGHT is None:
        pos = (y_tr==config.MINORITY_LABEL).sum()
        neg = (y_tr!=config.MINORITY_LABEL).sum()
        spw = max(1.0, neg / max(1, pos))
    else:
        spw = float(config.SCALE_POS_WEIGHT)

    xgb = XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
        eval_metric="auc", random_state=config.RANDOM_STATE, n_jobs=-1, tree_method="hist",
        scale_pos_weight=spw
    )
    xgb.fit(X_tr, y_tr)

    return {"DecisionTree": best_dt, "RandomForest": rf, "XGBoost": xgb}
''')

add("src/models/evaluate.py", r'''
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report, f1_score, precision_score, recall_score, accuracy_score
)
from ..utils.plots import plot_confusion, plot_roc, plot_pr

def find_best_threshold(y_true, y_score, method="youden"):
    fpr, tpr, thr = roc_curve(y_true, y_score)
    if method == "youden":
        j = tpr - fpr
        return thr[j.argmax()]
    elif method == "f1":
        prec, rec, thr2 = precision_recall_curve(y_true, y_score)
        f1s = 2*prec*rec/(prec+rec+1e-12)
        return thr2[np.nanargmax(f1s)]
    else:
        return 0.5

def evaluate_model(name, model, X_te, y_te, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_te)[:,1]
    else:
        y_score = model.decision_function(X_te)

    auc = roc_auc_score(y_te, y_score)
    thr = find_best_threshold(y_te, y_score, method="youden")
    y_pred = (y_score >= thr).astype(int)

    metrics = {
        "model": name,
        "roc_auc": auc,
        "threshold": thr,
        "f1": f1_score(y_te, y_pred),
        "precision": precision_score(y_te, y_pred, zero_division=0),
        "recall": recall_score(y_te, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_te, y_pred)
    }

    plot_roc(y_te, y_score, name, out_dir / f"roc_{name}.png")
    plot_pr(y_te, y_score, name, out_dir / f"pr_{name}.png")
    plot_confusion(y_te, y_pred, out_dir / f"cm_{name}.png", normalize=None)
    plot_confusion(y_te, y_pred, out_dir / f"cm_norm_{name}.png", normalize="true")

    with open(out_dir / f"classification_report_{name}.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y_te, y_pred, digits=4))

    return metrics
''')

add("src/models/scorecard.py", r'''
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from .. import config
from sklearn.linear_model import LogisticRegression

def _safe_div(a, b, eps=1e-9):
    return (a + eps) / (b + eps)

def woe_iv_binning(df: pd.DataFrame, y: pd.Series, num_bins=5, min_bin_pct=0.05, eps=1e-6):
    result = {}
    y = y.astype(int)
    total_good = (y==0).sum()
    total_bad = (y==1).sum()

    for col in df.columns:
        x = df[col]
        try:
            bins = np.unique(np.quantile(x.dropna(), q=np.linspace(0,1,num_bins+1)))
            bins[0] = -np.inf; bins[-1] = np.inf
        except Exception:
            bins = np.array([-np.inf, np.inf])

        cat = pd.cut(x, bins=bins, right=True, include_lowest=True)
        grp = pd.DataFrame({"x":x, "y":y, "bin":cat}).groupby("bin", dropna=False)
        tab = grp["y"].agg(["count","sum"]).rename(columns={"sum":"bad"})
        tab["good"] = tab["count"] - tab["bad"]

        tab["dist_good"] = _safe_div(tab["good"], total_good, eps)
        tab["dist_bad"]  = _safe_div(tab["bad"], total_bad, eps)

        tab["woe"] = np.log(_safe_div(tab["dist_good"], tab["dist_bad"], eps))
        tab["iv"] = (tab["dist_good"] - tab["dist_bad"]) * tab["woe"]

        tab = tab.reset_index()
        tab["bin_low"] = tab["bin"].apply(lambda b: b.left if hasattr(b,"left") else np.nan)
        tab["bin_high"] = tab["bin"].apply(lambda b: b.right if hasattr(b,"right") else np.nan)
        result[col] = tab[["bin_low","bin_high","count","good","bad","dist_good","dist_bad","woe","iv"]]
    return result

def apply_woe(df: pd.DataFrame, woe_maps: dict):
    out = {}
    for col, tab in woe_maps.items():
        lows = tab["bin_low"].to_numpy()
        highs = tab["bin_high"].to_numpy()
        w = tab["woe"].to_numpy()
        x = df[col].to_numpy()
        w_col = np.full_like(x, fill_value=np.nan, dtype=float)
        for i in range(len(w)):
            mask = (x > lows[i]) & (x <= highs[i])
            w_col[mask] = w[i]
        w_col = np.where(np.isnan(w_col), 0.0, w_col)
        out[col] = w_col
    return pd.DataFrame(out, index=df.index)

def train_scorecard(X_train_num: pd.DataFrame, y_train: pd.Series, save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    woe_maps = woe_iv_binning(X_train_num, y_train, num_bins=config.NUM_BINS,
                              min_bin_pct=config.MIN_BIN_PCT, eps=config.EPS)
    iv_tbl = []
    for col, tab in woe_maps.items():
        iv_tbl.append({"feature": col, "IV": float(tab["iv"].sum())})
        tab.to_csv(save_dir / f"binning_{col}.csv", index=False)
    pd.DataFrame(iv_tbl).sort_values("IV", ascending=False).to_csv(save_dir/"iv_overview.csv", index=False)

    Xw = apply_woe(X_train_num, woe_maps)
    lr = LogisticRegression(max_iter=200, solver="lbfgs")
    lr.fit(Xw, y_train)

    pdo = config.PDO; base_odds = config.BASE_ODDS; base_score = config.BASE_SCORE
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)

    coefs = pd.Series(lr.coef_[0], index=Xw.columns)
    points_tables = []
    for col, tab in woe_maps.items():
        tmp = tab.copy()
        beta = coefs[col]
        tmp["points"] = - factor * beta * tmp["woe"]
        tmp["feature"] = col
        points_tables.append(tmp[["feature","bin_low","bin_high","woe","points","iv"]])
    points_df = pd.concat(points_tables, axis=0).reset_index(drop=True)
    points_df.to_csv(config.TABLES/"scorecard_points.csv", index=False)

    sc_def = {
        "woe_maps": {k: v.to_dict(orient="list") for k,v in woe_maps.items()},
        "coef": coefs.to_dict(),
        "intercept": float(lr.intercept_[0]),
        "factor": float(factor),
        "offset": float(offset)
    }
    import json
    with open(save_dir/"scorecard_definition.json", "w") as f:
        json.dump(sc_def, f, indent=2)

    return sc_def

def score_customers(X_num: pd.DataFrame, sc_def: dict):
    woe_maps = {k: pd.DataFrame(v) for k,v in sc_def["woe_maps"].items()}
    Xw = apply_woe(X_num, woe_maps)
    beta = pd.Series(sc_def["coef"])
    intercept = sc_def["intercept"]
    factor = sc_def["factor"]; offset = sc_def["offset"]

    log_odds = intercept + (Xw @ beta).fillna(0.0)
    scores = offset - factor * log_odds
    prob = 1.0 / (1.0 + np.exp(-log_odds))
    return pd.DataFrame({"score": scores, "prob_default": prob}, index=Xw.index)
''')

add("src/pipeline.py", r'''
from __future__ import annotations
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler
from . import config
from .utils.io import ensure_dirs, read_csv, write_csv, save_obj
from .eda import eda_all
from .preprocess import detect_feature_types, build_preprocessor
from .models.train_classical import train_sklearn_logit, train_glm_binomial
from .models.train_trees import train_tree_models
from .models.evaluate import evaluate_model
from .models.scorecard import train_scorecard, score_customers

def run_all():
    ensure_dirs(
        config.DATA_RAW, config.DATA_PROCESSED, config.ARTIF_MODELS,
        config.ARTIF_PREP, config.ARTIF_BINNING, config.FIGURES,
        config.TABLES, config.LOGS
    )

    df = read_csv(config.RAW_CSV)
    assert config.TARGET in df.columns, f"Target '{config.TARGET}' not in dataframe!"
    y = df[config.TARGET].astype(int)
    X = df.drop(columns=[config.TARGET])

    id_col = next((c for c in config.ID_CANDIDATES if c in X.columns), None)
    ids = X[id_col] if id_col else pd.Series(range(len(X)), name="row_id")
    if id_col:
        X = X.drop(columns=[id_col])

    eda_all(df)

    num_cols, cat_cols = detect_feature_types(pd.concat([X,y], axis=1), target=config.TARGET)
    pre = build_preprocessor(num_cols, cat_cols)

    X_trainval, X_test, y_trainval, y_test, ids_trainval, ids_test = train_test_split(
        X, y, ids, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val, ids_train, ids_val = train_test_split(
        X_trainval, y_trainval, ids_trainval, test_size=config.VAL_SIZE, random_state=config.RANDOM_STATE, stratify=y_trainval
    )

    if config.USE_UNDERSAMPLE:
        rus = RandomUnderSampler(random_state=config.RANDOM_STATE)
        X_train, y_train = rus.fit_resample(X_train, y_train)

    Xtr = pre.fit_transform(X_train)
    Xva = pre.transform(X_val)
    Xte = pre.transform(X_test)

    num_names = num_cols
    cat_names = list(pre.named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(cat_cols)) if cat_cols else []
    feat_names = list(num_names) + list(cat_names)

    save_obj(pre, config.ARTIF_PREP / "preprocessor.joblib")

    logit = train_sklearn_logit(Xtr, y_train)
    _ = train_glm_binomial(Xtr, y_train, feat_names, out_txt=config.TABLES/"glm_summary.txt")

    trees = train_tree_models(Xtr, y_train)

    import pandas as pd
    metrics_rows = []
    for name, model in [("Logistic", logit)] + list(trees.items()):
        m_val = evaluate_model(name+"(val)", model, Xva, y_val, config.FIGURES)
        m_test = evaluate_model(name+"(test)", model, Xte, y_test, config.FIGURES)
        metrics_rows.append(m_val); metrics_rows.append(m_test)

    pd.DataFrame(metrics_rows).to_csv(config.TABLES/"metrics_summary.csv", index=False)

    save_obj(logit, config.ARTIF_MODELS/"logistic.joblib")
    for k,v in trees.items():
        save_obj(v, config.ARTIF_MODELS/f"{k}.joblib")

    for name, model in trees.items():
        if hasattr(model, "feature_importances_"):
            imp = pd.DataFrame({"feature": feat_names, "importance": model.feature_importances_}).sort_values("importance", ascending=False)
            imp.to_csv(config.TABLES[f"feature_importance_{name}.csv"], index=False)

    if num_cols:
        X_train_num = X_train[num_cols].reset_index(drop=True)
        sc_def = train_scorecard(X_train_num, y_train.reset_index(drop=True), save_dir=config.ARTIF_BINNING)

        X_num_all = X[num_cols].reset_index(drop=True)
        scores = score_customers(X_num_all, sc_def)
        scores = pd.concat([ids.reset_index(drop=True), scores], axis=1)
        scores.to_csv(config.DATA_PROCESSED/"scores.csv", index=False)

    print("\\n✅ DONE.")
    print(f"- Metrics: {config.TABLES/'metrics_summary.csv'}")
    print(f"- Figures: {config.FIGURES}")
    print(f"- Models:  {config.ARTIF_MODELS}")
    print(f"- Scores : {config.DATA_PROCESSED/'scores.csv'}")
''')

# ---------- create dirs & write ----------
dirs = [
    "src","src/utils","src/models","data/raw","data/processed",
    "artifacts/models","artifacts/preprocessing","artifacts/binning",
    "reports/figures","reports/tables","logs"
]
for d in dirs:
    (pathlib.Path(ROOT)/d).mkdir(parents=True, exist_ok=True)

for path, content in FILES.items():
    p = pathlib.Path(ROOT)/path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")

print(f"Scaffold created under: {pathlib.Path(ROOT).resolve()}")
