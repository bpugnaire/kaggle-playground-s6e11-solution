"""p004 - probe (not an experiment): RealMLP and TabM (pytabkit) speed, on the Mac and on a Kaggle T4.

For each model: train on fold 0's training rows for a FIXED number of epochs (no early stopping,
so the time per epoch is clean), predict fold 0's validation rows, report seconds per epoch,
prediction speed, AUC and the estimated time of a full 5-fold run.
- Mac (default): a stratified subset of N_ROWS_MAC rows and 2 epochs, only to measure speed.
- Kaggle: all fold-0 training rows, EPOCHS_KAGGLE epochs; GPU 0 runs RealMLP, GPU 1 runs TabM.
  The fold-0 AUC is then comparable to e012's fold 0 (0.94696) and e003 TabPFN's (0.94237).
Raw features only (pytabkit does its own preprocessing: numeric embeddings, one-hot / embeddings
for categories). pytabkit's internal validation split (best-epoch choice) comes from the training rows.

Run locally:  uv run python -m experiments.p004_nn_speed_probe
On Kaggle:    uv run python -m common.kaggle_kernel push experiments/p004_nn_speed_probe.py
"""

import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import basic_features, load_data
from common.tfm import sample_context

KAGGLE_PIP = ["pytabkit==1.8.0"]
KAGGLE_GPU = "NvidiaTeslaT4"
KAGGLE_MERGE = False

N_ROWS_MAC = 100_000
EPOCHS_MAC = 2
EPOCHS_KAGGLE = 16
BATCH_SIZE = 2048  # pytabkit's tip for >50k rows on GPU: larger batches


def make_model(name, device, n_epochs):
    from pytabkit import RealMLP_TD_Classifier, TabM_D_Classifier

    if name == "realmlp":
        return RealMLP_TD_Classifier(device=device, random_state=0, n_epochs=n_epochs, batch_size=BATCH_SIZE,
                                     val_metric_name="1-auc_ovr", verbosity=1)
    return TabM_D_Classifier(device=device, random_state=0, n_epochs=n_epochs, patience=10_000, batch_size=BATCH_SIZE,
                             val_metric_name="1-auc_ovr", verbosity=1)


if __name__ == "__main__":
    on_kaggle = bool(os.environ.get("S6E11_ON_KAGGLE"))
    worker, n_workers = int(os.environ.get("S6E11_WORKER", 0)), int(os.environ.get("S6E11_N_WORKERS", 1))
    names = ["realmlp", "tabm"] if n_workers == 1 else [["realmlp", "tabm"][worker]]
    if on_kaggle:
        device = "cuda"
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    epochs = EPOCHS_KAGGLE if on_kaggle else EPOCHS_MAC

    train, test, splits = load_data()
    X, y, _ = basic_features(train, test)
    tr, va = splits[0]
    X_tr, y_tr = X.iloc[tr], y.iloc[tr]
    if not on_kaggle:
        X_tr, y_tr = sample_context(X_tr, y_tr, N_ROWS_MAC, seed=0)
    X_va, y_va = X.iloc[va], y.iloc[va]
    rows_full = len(tr)

    for name in names:
        for dev in ([device, "cpu"] if device == "mps" else [device]):
            try:
                model = make_model(name, dev, epochs)
                t0 = time.time()
                model.fit(X_tr, y_tr)
                fit_s = time.time() - t0
                t0 = time.time()
                p = model.predict_proba(X_va)[:, 1]
                pred_rate = len(X_va) / (time.time() - t0)
                s_per_epoch_full = fit_s / epochs * rows_full / len(X_tr)
                print(f"RESULT {name} device={dev} rows={len(X_tr)} epochs={epochs}: fit {fit_s:.0f}s "
                      f"({fit_s / epochs:.1f}s/epoch) predict {pred_rate:.0f} rows/s AUC {roc_auc_score(y_va, p):.5f} | "
                      f"full fold ~{s_per_epoch_full:.0f}s/epoch -> 5 folds x 32 epochs ~{5 * 32 * s_per_epoch_full / 3600:.1f} h "
                      f"on one device", flush=True)
                break
            except Exception as e:
                print(f"RESULT {name} device={dev}: failed with {type(e).__name__}: {str(e)[:300]}", flush=True)
