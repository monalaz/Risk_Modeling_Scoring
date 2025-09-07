import pandas as pd
import numpy as np

DELINQ_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]

def _clip_by_q(df: pd.DataFrame, col: str, q=0.99):
    hi = df[col].quantile(q)
    df[col] = np.where(df[col] > hi, hi, df[col])

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """GMSC verisi için pratik temizlik:
    - 'Unnamed: 0' kolonu düş
    - age < 18 satırlarını at (veya clip)
    - RUUL & DebtRatio aşırı değerleri %99 persentilde kırp
    - gecikme sayaçlarını 13'te tavanla (96/98 kodlarını bastırır)
    """
    df = df.copy()

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    if "age" in df.columns:
        df = df[df["age"].fillna(0) >= 18]   # alternatif: df["age"] = df["age"].clip(lower=18)

    for c in ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio"]:
        if c in df.columns and df[c].notna().any():
            _clip_by_q(df, c, 0.99)

    for c in DELINQ_COLS:
        if c in df.columns:
            df[c] = df[c].clip(upper=13)

    if "SeriousDlqin2yrs" in df.columns:
        df = df.dropna(subset=["SeriousDlqin2yrs"])

    return df
