from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import statsmodels.api as sm
from pathlib import Path

def train_sklearn_logit(X_tr, y_tr):
    # class_weight='balanced' → dengesiz veri için faydalı
    model = LogisticRegression(max_iter=200, class_weight="balanced", solver="lbfgs")
    model.fit(X_tr, y_tr)
    return model

def train_glm_binomial(X_tr, y_tr, feature_names, out_txt: Path):
    """
    GLM Binomial (logit) — index hizalaması güvenli:
    - y: Seri'ye çevrilip reset_index
    - X: DataFrame'e çevrilip aynı index’e set ediliyor
    """
    # y'yi seri yap ve sıfırdan index ver
    y = pd.Series(y_tr).reset_index(drop=True)

    # X'i feature isimleriyle DataFrame yap ve aynı index'e hizala
    X_df = pd.DataFrame(X_tr, columns=list(feature_names)).reset_index(drop=True)
    X_df.index = y.index

    # Güvenlik: herhangi bir kalıntı NaN varsa doldur (normalde olmamalı)
    if X_df.isna().any().any():
        X_df = X_df.fillna(0.0)

    # Sabit terim ekle
    Xc = sm.add_constant(X_df, has_constant="add")

    # GLM (Binomial) modelini fit et
    glm = sm.GLM(y.astype(float), Xc, family=sm.families.Binomial())
    res = glm.fit()

    # Özeti diske yaz
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(res.summary().as_text())

    return res
