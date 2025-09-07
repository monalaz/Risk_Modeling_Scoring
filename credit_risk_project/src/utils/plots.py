import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
from pathlib import Path

def save_figure(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()

def plot_confusion(y_true, y_pred, path: Path, normalize=None):
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, normalize=normalize, ax=ax)
    ax.set_title("Confusion Matrix" + (f" (normalize={normalize})" if normalize else ""))
    save_figure(path)

def plot_roc(y_true, y_score, estimator_name: str, path: Path):
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_true, y_score, name=estimator_name, ax=ax)
    ax.plot([0,1],[0,1],'--', linewidth=1)
    ax.set_title(f"ROC — {estimator_name}")
    save_figure(path)

def plot_pr(y_true, y_score, estimator_name: str, path: Path):
    fig, ax = plt.subplots()
    PrecisionRecallDisplay.from_predictions(y_true, y_score, name=estimator_name, ax=ax)
    ax.set_title(f"Precision–Recall — {estimator_name}")
    save_figure(path)
