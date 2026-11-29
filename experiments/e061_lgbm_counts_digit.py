"""e061 - shallow LightGBM (4 leaves) on e017 encodings + digit keys + the row count of every encoded key.

Parent: e036 (LightGBM on e017 features, depth 3, CV 0.95033). Settings and features come from the LightGBM screen
(eda/13_lgbm_screen.py, same folds; base = raw + e017 TE with these settings, 0.95071):
- settings: 4 leaves, lr 0.03, a FIXED 3000 trees (the screen's AUC curve is flat between 2000 and 3000, lower at
  4000), colsample 0.5, subsample 0.8, min_child_samples 100, lambda 1 (the public GLM-boost tree settings);
- row counts of every key (+0.00026) and the e055 digit keys (int(x/10), int(10x), leading digits; +0.00010):
  together +0.00029 on 5/5 folds (screen: 0.95100).
Not included because they hurt the trees in the screen: pair TEs (-0.0004), TE of all raw columns, extra smoothings.
Counts and digit keys are label-free (train + test). Encodings inside each fold (inner folds for training rows).

Run: uv run python -m experiments.e061_lgbm_counts_digit
"""

import numpy as np

from common.cv import run_cv
from common.feature_sets import TE_COLS
from common.features import add_target_encoding
from experiments.e055_xgb_glm_boost_allkeys import load_features as load_e055

EXP_ID = "e061_lgbm_counts_digit"
DESCRIPTION = "shallow LightGBM (4 leaves, 3000 trees) on raw + TE of e017 keys and digit keys + counts of every key"
PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=4, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255, verbose=-1, n_jobs=8)


def load_features():
    """raw 24 columns + helper keys (e017 parts/tokens + digit keys) + counts of the encoded keys."""
    X, y, X_test, splits, te_cols, helper, cnt_cols = load_e055()
    keys = TE_COLS + helper
    keep_cnt = {f"cnt_{k}" for k in keys}
    drop = [c for c in X.columns if c.startswith("cnt_") and c not in keep_cnt]
    return X.drop(columns=drop), y, X_test.drop(columns=drop), splits, keys, helper


def make_fit_predict(keys, helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import lightgbm as lgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, keys, smoothing=20, seed=seed)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        m = lgb.LGBMClassifier(**PARAMS, random_state=seed).fit(X_tr, y_tr)
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_test)[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, keys, helper = load_features()
    print(f"{len(keys)} encoded keys, {X.shape[1] - len(helper)} model inputs before encoding", flush=True)
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(keys, helper), X, y, X_test, splits,
           {**PARAMS, "te_keys": keys, "helper_te_cols": helper})
