"""Helpers for tabular foundation models (TabPFN, TabICL).

A TFM does not "train" the way XGBoost does. `fit()` just stores a set of
labelled rows (the *context*), and `predict()` runs a big pretrained transformer
that looks at the context and the new rows together (in-context learning).

Two consequences:
- Cost grows with context size x number of predicted rows, so we can't always
  use all 560k training rows as context. `sample_context` picks a subset.
- Predicting 440k rows at once (one valid fold + test) won't fit in GPU memory,
  so `predict_in_chunks` goes through them in batches.
"""

import time

import numpy as np
from sklearn.model_selection import train_test_split


def sample_context(X_tr, y_tr, n_context, seed):
    """Stratified random subset of the training fold (keeps the 1.7% fraud rate)."""
    if n_context is None or n_context >= len(X_tr):
        return X_tr, y_tr
    X_ctx, _, y_ctx, _ = train_test_split(X_tr, y_tr, train_size=n_context, stratify=y_tr, random_state=seed)
    return X_ctx, y_ctx


def predict_in_chunks(model, X, chunk_size, label=""):
    """predict_proba(X)[:, 1] in batches of `chunk_size` rows, with a progress line."""
    out, t0 = [], time.time()
    for i in range(0, len(X), chunk_size):
        out.append(model.predict_proba(X.iloc[i : i + chunk_size])[:, 1])
        done = min(i + chunk_size, len(X))
        if (i // chunk_size) % 10 == 0 or done == len(X):
            rate = done / (time.time() - t0)
            print(f"  {label} {done}/{len(X)} rows ({rate:.0f} rows/s)", flush=True)
    return np.concatenate(out)


TABPFN_DATASET = "bpugnaire/s6e11-tabpfn-3-5-weights"  # private Kaggle dataset with the TabPFN-3.5 checkpoint


def tabpfn_model_path():
    """On Kaggle: the checkpoint from our private dataset (no licence token needed).
    Locally: "auto" (uses the cached download, licence already accepted)."""
    from pathlib import Path

    found = sorted(Path("/kaggle/input").rglob("tabpfn-v3.5-*.safetensors")) if Path("/kaggle/input").exists() else []
    return str(found[0]) if found else "auto"
