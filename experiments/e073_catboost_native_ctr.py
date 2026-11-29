"""e073 - CatBoost with its OWN target statistics (ordered CTRs) instead of our target encoding.

Parent: e071 (CatBoost on e063's inputs, our TE). One change: the encoding method. None of our target encodings
are given; instead the keys we would encode (exact values of the 5 TE columns, int/dec parts, GPT-2 token keys,
digit keys) are passed as CatBoost categorical columns, and CatBoost computes its ordered target statistics
(each row's statistic uses only the rows "before" it in a random permutation, re-drawn per tree) inside training.
Raw numeric columns and the row counts stay as numbers; raw categoricals stay categoricals. Pooled keys have no
CatBoost equivalent (they share a code space across columns) and are left out.
max_ctr_complexity=1 (one-column statistics only; CatBoost's automatic combinations are much slower on CPU).
Why: a member that sees the same information through a DIFFERENT encoding algorithm should make different mistakes
than our TE-based members (the stack's gains came from members with a different view, e060/e066/e042).
Fold-honest by construction: CatBoost only sees the fold's training labels.

Run: uv run python -m experiments.e073_catboost_native_ctr
"""

import numpy as np
import pandas as pd

from common.cv import run_cv
from common.feature_sets import TE_COLS
from experiments.e048_catboost_tuned_shallow_gpu import PARAMS as E048
from experiments.e063_lgbm_pooled_tokens import load_features as load_e063

EXP_ID = "e073_catboost_native_ctr"
DESCRIPTION = "CatBoost (e048 settings, CPU) with its own ordered target statistics on our keys as categoricals, no TE"
PARAMS = {**E048, "max_ctr_complexity": 1}


def load_features():
    """e063's frame without the pooled codes; the 5 TE columns get categorical copies (label-free codes)."""
    X, y, X_test, splits, keys, helper, groups = load_e063()
    pool = [c for cols in groups.values() for c in cols]
    X, X_test = X.drop(columns=pool), X_test.drop(columns=pool)
    for c in TE_COLS:
        codes = pd.factorize(pd.concat([X[c], X_test[c]], ignore_index=True))[0]
        X[f"cat_{c}"], X_test[f"cat_{c}"] = codes[:len(X)], codes[len(X):]
    cat_keys = helper + [f"cat_{c}" for c in TE_COLS]
    for d in (X, X_test):
        d[cat_keys] = d[cat_keys].astype(np.int64)
    return X, y, X_test, splits, cat_keys


def make_fit_predict(cat_keys):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        from catboost import CatBoostClassifier

        cats = cat_keys + [c for c in X_tr.columns if str(X_tr[c].dtype) == "category"]
        m = CatBoostClassifier(**PARAMS, task_type="CPU", thread_count=-1, random_seed=seed, verbose=False,
                               cat_features=cats).fit(X_tr, y_tr)
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_test)[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, cat_keys = load_features()
    print(f"{len(cat_keys)} keys as CatBoost categoricals, {X.shape[1]} columns", flush=True)
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(cat_keys), X, y, X_test, splits,
           {**PARAMS, "device": "CPU", "cat_keys": cat_keys})
