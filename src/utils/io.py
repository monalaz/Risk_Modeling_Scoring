from __future__ import annotations
import pandas as pd
from pathlib import Path
import joblib

def ensure_dirs(*paths: Path):
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)

def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

def write_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True
                      )
    df.to_csv(path, index=False)

def save_obj(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)

def load_obj(path: Path):
    return joblib.load(path)

def short_path(path: Path) -> str:
    from .. import config
    try:
        return str(path.resolve().relative_to(config.PROJECT_ROOT))
    except Exception:
        return str(path)
