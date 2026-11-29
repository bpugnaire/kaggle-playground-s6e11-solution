"""e007 - e004 (tuned XGBoost) + target encoding of 5 cols.

Parent: e004 (compare per fold with e009 = e004 on CPU, since this runs on CPU). One change: add te_<col> features = smoothed fraud rate per exact value,
for the 5 columns that helped on their own in the screen (drops distance and velocity, which were slightly negative, 2/5 folds).
Hypothesis: the depth scan showed the signal is nearly "one column at a time", and a target
encoding hands the shallow trees each column's fraud curve directly, so it should help
XGBoost at least as much as it helped LightGBM.

No leakage: encodings are fitted inside each training fold (inner 5-fold for the training
rows themselves), see common/features.py. XGBoost settings are unchanged from e004.

Run (CPU is fine): uv run python -m experiments.e007_xgb_te5
"""

import os

from common.cv import run_cv
from common.data import basic_features, load_data
from common.features import add_target_encoding
from experiments.e004_xgb_tuned import CONFIG as PARENT_CONFIG

KAGGLE_PIP = ["xgboost==3.4.1"]
KAGGLE_GPU = "NvidiaTeslaT4"

EXP_ID = "e007_xgb_te5"
TE_COLS = ["amount_usd", "hours_since_last_txn", "account_balance_usd", "merchant_risk_score", "customer_age"]
DESCRIPTION = "e004 + target encoding of 5 cols"
CONFIG = {**PARENT_CONFIG, "te_cols": TE_COLS, "te_smoothing": 20, "te_inner_folds": 5}


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    import xgboost as xgb

    X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS, smoothing=20)
    params = {k: v for k, v in CONFIG.items() if not k.startswith("te_")}
    device = "cuda" if os.environ.get("S6E11_ON_KAGGLE") else "cpu"
    model = xgb.XGBClassifier(**params, device=device, random_state=seed)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
