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
