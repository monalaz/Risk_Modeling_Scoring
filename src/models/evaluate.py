from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    classification_report, f1_score, precision_score, recall_score, accuracy_score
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

    # plots
    plot_roc(y_te, y_score, name, out_dir / f"roc_{name}.png")
    plot_pr(y_te, y_score, name, out_dir / f"pr_{name}.png")
    plot_confusion(y_te, y_pred, out_dir / f"cm_{name}.png", normalize=None, title=f"CM — {name}")
    plot_confusion(y_te, y_pred, out_dir / f"cm_norm_{name}.png", normalize="true", title=f"CM (norm) — {name}")

    # report
    with open(out_dir / f"classification_report_{name}.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y_te, y_pred, digits=4))

    return metrics
