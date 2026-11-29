"""e032 - "Naive Bayes" fraud score: add up each column's fraud log-odds. No model is trained.

Parent: e001 (raw columns). Different idea, the simplest possible model:
  score(row) = sum over the 24 columns of [ logit(fraud rate of this row's value) - logit(overall fraud rate) ]
The fraud rate per value (smoothed, as in our target encoding) is computed on the training fold only.
This is Naive Bayes: it assumes the columns are independent given the label, so their evidence just adds up.
Why: the depth-1 scan says the signal is nearly "one column at a time". This shows how far that idea goes
with zero fitting, and it is about as different from the trees as a model can be.

Run: uv run python -m experiments.e032_naive_bayes_te
"""

import numpy as np
import pandas as pd

from common.cv import run_cv
from common.data import basic_features, load_data

EXP_ID = "e032_naive_bayes_te"
DESCRIPTION = "Naive Bayes: sum of per-column fraud log-odds (smoothed rate per exact value), no training"
CONFIG = {"model": "naive Bayes via per-value fraud rates", "smoothing": 20, "columns": "all 24 raw columns"}


def _logit(a):
    a = np.clip(a, 1e-6, 1 - 1e-6)
    return np.log(a / (1 - a))


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    y_arr = y_tr.to_numpy()
    prior = y_arr.mean()
    z_va, z_te = np.zeros(len(X_va)), np.zeros(len(X_test))
    for c in X_tr.columns:
        g = pd.DataFrame({"v": X_tr[c].astype(str).to_numpy(), "y": y_arr}).groupby("v")["y"].agg(["sum", "count"])
        rate = (g["sum"] + CONFIG["smoothing"] * prior) / (g["count"] + CONFIG["smoothing"])
        lo = _logit(rate) - _logit(prior)  # evidence of this value, 0 for unseen values
        z_va += X_va[c].astype(str).map(lo).fillna(0.0).to_numpy()
        z_te += X_test[c].astype(str).map(lo).fillna(0.0).to_numpy()
    return 1 / (1 + np.exp(-z_va)), 1 / (1 + np.exp(-z_te))


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
