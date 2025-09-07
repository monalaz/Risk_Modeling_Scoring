from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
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
from .utils.console import section, info, kv, rel, print_df


def _manifest_row(p: Path) -> dict:
    """Manifest için tek satır (göreli path + boyut)."""
    try:
        sz = p.stat().st_size
    except Exception:
        sz = -1
    return {"path": rel(p), "size_bytes": sz}


def run_all():
    # ---------------------------------------------------------------------
    # SETUP
    # ---------------------------------------------------------------------
    section("SETUP")
    ensure_dirs(
        config.DATA_RAW, config.DATA_PROCESSED, config.ARTIF_MODELS,
        config.ARTIF_PREP, config.ARTIF_BINNING, config.FIGURES,
        config.TABLES, config.LOGS
    )
    kv("[PROJECT_ROOT]", ".")
    kv("[RAW_CSV]     ", rel(config.RAW_CSV))

    # --- data -------------------------------------------------------------
    df = read_csv(config.RAW_CSV)
    assert config.TARGET in df.columns, f"Target '{config.TARGET}' not in dataframe!"
    y = df[config.TARGET].astype(int)
    X = df.drop(columns=[config.TARGET])

    # id sütunu (varsa)
    id_col = next((c for c in config.ID_CANDIDATES if c in X.columns), None)
    ids = X[id_col] if id_col else pd.Series(range(len(X)), name="row_id")
    if id_col:
        X = X.drop(columns=[id_col])

    info(f"Data shape: X={X.shape}, y={y.shape}, id_col={id_col if id_col else 'None'}")

    # ---------------------------------------------------------------------
    # EDA
    # ---------------------------------------------------------------------
    section("EDA")
    eda_all(df)
    info("Özet ve görseller 'reports/tables' ve 'reports/figures' içine yazıldı.")

    # --- types & preprocess ----------------------------------------------
    num_cols, cat_cols = detect_feature_types(pd.concat([X, y], axis=1), target=config.TARGET)
    info(f"Detected: {len(num_cols)} numeric, {len(cat_cols)} categorical")
    pre = build_preprocessor(num_cols, cat_cols)

    # --- split train/val/test --------------------------------------------
    X_trainval, X_test, y_trainval, y_test, ids_trainval, ids_test = train_test_split(
        X, y, ids, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val, ids_train, ids_val = train_test_split(
        X_trainval, y_trainval, ids_trainval, test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE, stratify=y_trainval
    )
    info(f"Splits: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # --- optional undersampling on train only ----------------------------
    if config.USE_UNDERSAMPLE:
        rus = RandomUnderSampler(random_state=config.RANDOM_STATE)
        X_train, y_train = rus.fit_resample(X_train, y_train)
        info(f"After undersample: train={len(X_train)}")

    # --- fit preprocessor on train ---------------------------------------
    Xtr = pre.fit_transform(X_train)
    Xva = pre.transform(X_val)
    Xte = pre.transform(X_test)

    # feature names after OHE
    num_names = list(num_cols)
    cat_names: list[str] = []
    try:
        if cat_cols:
            cat_pipe = pre.named_transformers_.get("cat", None)
            if cat_pipe is not None and hasattr(cat_pipe, "named_steps"):
                ohe = cat_pipe.named_steps.get("ohe", None)
                if ohe is not None and hasattr(ohe, "get_feature_names_out"):
                    cat_names = list(ohe.get_feature_names_out(cat_cols))
    except Exception:
        cat_names = []
    feat_names = num_names + cat_names

    save_obj(pre, config.ARTIF_PREP / "preprocessor.joblib")
    kv("[WRITE] Preprocessor →", rel(config.ARTIF_PREP / "preprocessor.joblib"))

    # ---------------------------------------------------------------------
    # MODEL TRAINING
    # ---------------------------------------------------------------------
    section("MODEL TRAINING")
    logit = train_sklearn_logit(Xtr, y_train)
    glm_res = train_glm_binomial(Xtr, y_train, feat_names, out_txt=config.TABLES / "glm_summary.txt")
    kv("[GLM] AIC:", f"{getattr(glm_res, 'aic', None)}")
    kv("[WRITE] GLM summary →", rel(config.TABLES / "glm_summary.txt"))

    trees = train_tree_models(Xtr, y_train)

    # ---------------------------------------------------------------------
    # EVALUATION
    # ---------------------------------------------------------------------
    section("EVALUATION")
    metrics_rows: list[dict] = []
    for name, model in [("Logistic", logit)] + list(trees.items()):
        m_val = evaluate_model(name + "(val)", model, Xva, y_val, config.FIGURES)
        m_test = evaluate_model(name + "(test)", model, Xte, y_test, config.FIGURES)
        metrics_rows.append(m_val)
        metrics_rows.append(m_test)

    metrics_path = config.TABLES / "metrics_summary.csv"
    mdf = pd.DataFrame(metrics_rows)[
        ["model", "roc_auc", "threshold", "f1", "precision", "recall", "accuracy"]
    ]
    mdf = mdf.round({"roc_auc": 4, "threshold": 4, "f1": 4, "precision": 4, "recall": 4, "accuracy": 4})
    mdf.to_csv(metrics_path, index=False)
    kv("[WRITE] Metrics →", rel(metrics_path))
    print_df(mdf, title="[METRICS SUMMARY]")

    # modelleri kaydet
    save_obj(logit, config.ARTIF_MODELS / "Logistic.joblib")
    kv("[WRITE] Logistic model →", rel(config.ARTIF_MODELS / "Logistic.joblib"))
    for k, v in trees.items():
        save_obj(v, config.ARTIF_MODELS / f"{k}.joblib")
        kv(f"[WRITE] {k} model →", rel(config.ARTIF_MODELS / f"{k}.joblib"))

        if hasattr(v, "feature_importances_"):
            imp = pd.DataFrame(
                {"feature": feat_names, "importance": v.feature_importances_}
            ).sort_values("importance", ascending=False)
            imp_path = config.TABLES / f"feature_importance_{k}.csv"
            imp.to_csv(imp_path, index=False)
            kv(f"[WRITE] Feature importances ({k}) →", rel(imp_path))

    # ---------------------------------------------------------------------
    # SCORECARD
    # ---------------------------------------------------------------------
    section("SCORECARD")
    scores_path = None
    if num_cols:
        X_train_num = X_train[num_cols].reset_index(drop=True)
        sc_def = train_scorecard(
            X_train_num, y_train.reset_index(drop=True), save_dir=config.ARTIF_BINNING
        )

        X_num_all = X[num_cols].reset_index(drop=True)
        scores = score_customers(X_num_all, sc_def)
        scores = pd.concat([ids.reset_index(drop=True), scores], axis=1)

        scores_path = config.DATA_PROCESSED / "scores.csv"
        scores.to_csv(scores_path, index=False)
        kv("[WRITE] Scores →", rel(scores_path))
        info("\n[SCORES HEAD]")
        print_df(scores.head(5).reset_index(drop=True))
    else:
        info("Sayısal özellik yok; scorecard atlandı.")

    # ---------------------------------------------------------------------
    # OUTPUT MANIFEST
    # ---------------------------------------------------------------------
    section("OUTPUT MANIFEST")
    produced: list[dict] = []
    for base in [config.REPORTS, config.ARTIFACTS, config.DATA_PROCESSED]:
        if base.exists():
            for p in base.rglob("*.*"):
                produced.append(_manifest_row(p))

    man = pd.DataFrame(produced).sort_values("path")
    man_path = config.TABLES / "run_manifest.csv"
    man.to_csv(man_path, index=False)
    kv("[WRITE] Manifest →", rel(man_path))

    if not man.empty:
        info("\n[WRITTEN FILES]")
        print_df(man, max_rows=20)
    else:
        info("Manifest boş; dosya üretilmemiş olabilir.")

    section("OUTPUTS")
    kv("- Metrics :", rel(metrics_path))
    kv("- Figures :", rel(config.FIGURES))
    kv("- Models  :", rel(config.ARTIF_MODELS))
    if scores_path:
        kv("- Scores  :", rel(scores_path))
    kv("- Manifest:", rel(man_path))
