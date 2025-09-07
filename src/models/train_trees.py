from __future__ import annotations
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from .. import config

def train_tree_models(X_tr, y_tr):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.RANDOM_STATE)

    # Decision Tree (küçük grid)
    dt = DecisionTreeClassifier(random_state=config.RANDOM_STATE, class_weight="balanced")
    dt_grid = {"max_depth":[3,5,7,9], "min_samples_split":[2,10,50]}
    dt_cv = GridSearchCV(dt, dt_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    dt_cv.fit(X_tr, y_tr)
    best_dt = dt_cv.best_estimator_

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=400, random_state=config.RANDOM_STATE,
        class_weight="balanced_subsample", max_depth=None, n_jobs=-1
    )
    rf.fit(X_tr, y_tr)

    # XGBoost (class imbalance için scale_pos_weight)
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
