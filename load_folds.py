"""Load the shared S6E11 folds before sorting, filtering, or preprocessing train.

Keep fold.npy and fold.meta.json together. Requires only NumPy and pandas.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def load_shared_folds(train, fold_path="fold.npy"):
    """Return (row_fold_ids, [(training_positions, validation_positions), ...])."""
    path = Path(fold_path)
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["fold_file_sha256"]:
        raise ValueError("Fold file checksum mismatch: use the original shared file.")
    if len(train) != meta["n_rows"]:
        raise ValueError("Training row count differs from the original competition data.")
    if not train["id"].is_unique or train["id"].isna().any():
        raise ValueError("Training IDs must be unique and nonmissing.")
    if not train["is_fraud"].isin([0, 1]).all():
        raise ValueError("is_fraud must contain only 0 and 1.")
    signature = hashlib.sha256(
        train["id"].to_numpy(dtype="<i8").tobytes()
        + train["is_fraud"].to_numpy(dtype="int8").tobytes()
    ).hexdigest()
    if signature != meta["ordered_ids_targets_sha256"]:
        raise ValueError("Training IDs, labels, or row order differ from the shared folds.")
    fold_ids = np.load(path, allow_pickle=False)
    if fold_ids.shape != (len(train),) or fold_ids.dtype != np.dtype("int8"):
        raise ValueError("Unexpected fold array shape or dtype.")
    if not np.array_equal(np.unique(fold_ids), np.arange(meta["n_splits"])):
        raise ValueError("Unexpected fold numbers.")
    splits = [
        (np.flatnonzero(fold_ids != k), np.flatnonzero(fold_ids == k))
        for k in range(meta["n_splits"])
    ]
    return fold_ids, splits
