from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from .. import config
from sklearn.linear_model import LogisticRegression

def _safe_div(a, b, eps=1e-9):
    return (a + eps) / (b + eps)

def woe_iv_binning(df: pd.DataFrame, y: pd.Series, num_bins=5, min_bin_pct=0.05, eps=1e-6):
    """Kuantil binleme + WOE/IV (sayısal değişkenler için)."""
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
        grp = pd.DataFrame({"x": x, "y": y, "bin": cat}).groupby("bin", dropna=False, observed=False)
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
    # IV tablosu + her feature için binning CSV
    iv_tbl = []
    for col, tab in woe_maps.items():
        iv_tbl.append({"feature": col, "IV": float(tab["iv"].sum())})
        tab.to_csv(save_dir / f"binning_{col}.csv", index=False)
    pd.DataFrame(iv_tbl).sort_values("IV", ascending=False).to_csv(save_dir/"iv_overview.csv", index=False)

    # WOE dönüşümü + logit
    Xw = apply_woe(X_train_num, woe_maps)
    lr = LogisticRegression(max_iter=200, solver="lbfgs")
    lr.fit(Xw, y_train)

    # PDO skalası
    factor = config.PDO / np.log(2.0)
    offset = config.BASE_SCORE - factor * np.log(config.BASE_ODDS)

    # Puan tablosu (her bin için)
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
