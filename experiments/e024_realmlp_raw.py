"""e024 - RealMLP (pytabkit RealMLP-TD defaults), raw features, on the Mac GPU (MPS).

Parent: e001 (same raw features, different model family: a neural network).
Hypothesis: RealMLP was in nearly every top Playground stack (S6E7, S6E8, S6E10; research/fe_summary.md).
A neural net learns smooth functions of the inputs (with learned numeric embeddings), so its errors
should differ from the trees' and add to the stack. Raw features on purpose: it doesn't depend on our
fine-grained target encodings, whose test-time value is in doubt (plan.md, CV vs LB).

Settings: RealMLP-TD defaults (automatic preprocessing, numeric embeddings, label smoothing), except
batch_size 2048 and 32 epochs to fit a large dataset (pytabkit's own tip; p004: ~13 s/epoch per fold on MPS).
RealMLP picks its best epoch on an internal 20% split of the TRAINING rows (val_fraction default),
never on the fold we score.

Run: uv run python -m experiments.e024_realmlp_raw
"""

import os

import torch

from common.cv import run_cv
from common.data import basic_features, load_data

KAGGLE_PIP = ["pytabkit==1.8.0"]
KAGGLE_GPU = "NvidiaTeslaT4"

EXP_ID = "e024_realmlp_raw"
DESCRIPTION = "RealMLP-TD (pytabkit), raw features, 32 epochs, batch 2048"
CONFIG = {"package": "pytabkit==1.8.0", "model": "RealMLP_TD_Classifier", "n_epochs": 32, "batch_size": 2048,
          "val_metric_name": "1-auc_ovr"}


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    from pytabkit import RealMLP_TD_Classifier

    if os.environ.get("S6E11_ON_KAGGLE"):
        device = "cuda"
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = RealMLP_TD_Classifier(device=device, random_state=seed, n_epochs=CONFIG["n_epochs"],
                                  batch_size=CONFIG["batch_size"], val_metric_name=CONFIG["val_metric_name"])
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
