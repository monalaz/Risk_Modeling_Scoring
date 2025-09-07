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
        others = [c for c in cols if c not in num_fixed + cat_fixed]
        for c in others:
            if pd.api.types.is_numeric_dtype(df[c]):
                num_cols.append(c)
            else:
                cat_cols.append(c)
    else:
        num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
        cat_cols = [c for c in cols if c not in num_cols]

    id_like = set([c for c in df.columns for cand in config.ID_CANDIDATES if c.lower() == cand.lower()])
    num_cols = [c for c in num_cols if c not in id_like]
    cat_cols = [c for c in cat_cols if c not in id_like]

    return num_cols, cat_cols

def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # sklearn sürümüne dayanıklı OHE: önce yeni argümanla dene, olmazsa eskiye düş.
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # sklearn<1.2
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", ohe),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )
    return pre
