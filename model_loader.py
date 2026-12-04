"""Load the registered Random Forest pipeline outside the training script.

The model was saved while ScaledKNNImputer lived in the training script's
__main__ module, so skops looks for `__main__.ScaledKNNImputer` when loading.
We publish the class there first. Models saved after the pipeline is updated
to import the class from imputers.py resolve through `imputers` instead.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as sio

import imputers
from imputers import ScaledKNNImputer
from risk_utils import risk_category

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
DATA_DIR = ROOT / "app_data"

TRUSTED_TYPES = [
    "__main__.ScaledKNNImputer",
    "imputers.ScaledKNNImputer",
    "sklearn.tree._tree.Tree",
]


def load_model(path=None):
    path = Path(path) if path else MODEL_DIR / "model.skops"
    sys.modules["__main__"].ScaledKNNImputer = ScaledKNNImputer
    return sio.load(path, trusted=TRUSTED_TYPES)


def load_metadata():
    return json.loads((DATA_DIR / "agri_model_metadata.json").read_text())


def feature_names():
    return list(json.loads((MODEL_DIR / "input_example.json").read_text())["columns"])


def score(model, df, threshold):
    """Return df with distress_probability, alert flag and risk_category."""
    cols = feature_names()
    X = df.reindex(columns=cols).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    proba = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["distress_probability"] = proba
    out["alert"] = (proba >= threshold).astype(int)
    out["risk_category"] = risk_category(proba, threshold)
    return out
