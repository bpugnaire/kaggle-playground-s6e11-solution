"""Load the competition data and the shared folds.

Every experiment starts with `load_data()`, so every model sees the same rows in
the same order and the same 5 folds as our teammate.
"""

import os
from pathlib import Path

import pandas as pd

from load_folds import load_shared_folds

ROOT = Path(__file__).resolve().parents[1]


def _find_raw_dir():
    """Local: data/raw. On Kaggle: wherever the competition data is mounted."""
    if os.environ.get("S6E11_DATA_DIR"):
        return Path(os.environ["S6E11_DATA_DIR"])
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for csv in sorted(kaggle_input.rglob("train.csv")):
            if (csv.parent / "sample_submission.csv").exists():
                return csv.parent
    return ROOT / "data" / "raw"


RAW = _find_raw_dir()

TARGET = "is_fraud"
ID = "id"


def load_data():
    """Return (train, test, splits).

    `splits` is a list of 5 (train_positions, valid_positions) pairs.
    Never sort or filter `train` before calling this: the folds are tied to the
    original row order, and `load_shared_folds` checks it.
    """
    train = pd.read_csv(RAW / "train.csv")
    test = pd.read_csv(RAW / "test.csv")
    _, splits = load_shared_folds(train, fold_path=ROOT / "fold.npy")
    train[TARGET] = train[TARGET].astype(int)
    return train, test, splits


def basic_features(train, test):
    """Minimal preprocessing that works for tree models.

    - bool columns -> 0/1
    - text columns -> pandas 'category' (same categories in train and test)

    Returns (X, y, X_test). Copy this into an experiment and change it there
    when you want to test a new feature idea.
    """
    y = train[TARGET]
    X = train.drop(columns=[ID, TARGET])
    X_test = test.drop(columns=[ID])

    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(int)
            X_test[col] = X_test[col].astype(int)
        elif not pd.api.types.is_numeric_dtype(X[col]):
            cats = sorted(set(X[col].dropna()) | set(X_test[col].dropna()))
            X[col] = pd.Categorical(X[col], categories=cats)
            X_test[col] = pd.Categorical(X_test[col], categories=cats)
    return X, y, X_test
