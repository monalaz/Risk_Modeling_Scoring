import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
from pathlib import Path

def save_figure(path: Path, dpi: int = 130):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()

def plot_confusion(y_true, y_pred, path: Path, normalize=None, title="Confusion Matrix"):
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, normalize=normalize, ax=ax)
    ax.set_title(title + (f" (normalize={normalize})" if normalize else ""))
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
