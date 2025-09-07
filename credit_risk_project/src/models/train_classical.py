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
