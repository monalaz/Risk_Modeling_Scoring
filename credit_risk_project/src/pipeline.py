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
