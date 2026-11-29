"""e010 - e008 (spline GAM) + target encoding of the same 5 columns as e007.

Parent: e008. One change: add te_<col> for amount_usd, hours_since_last_txn, account_balance_usd,
merchant_risk_score, customer_age (each then gets its own spline curve, like any numeric column).
Hypothesis: target encoding gave XGBoost +0.0012. A GAM's splines are smooth, so they can't follow
value-by-value jumps in the fraud rate at all; the encoding hands those jumps over directly, so the
GAM may gain even more, and it was already our best stacking partner.

No leakage: encodings fitted inside each training fold (common/features.py).

Run: uv run python -m experiments.e010_gam_te5
"""

from common.cv import run_cv
from common.data import basic_features, load_data
from common.features import add_target_encoding
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e008_gam_splines import CONFIG as PARENT_CONFIG
from experiments.e008_gam_splines import build_model

EXP_ID = "e010_gam_te5"
DESCRIPTION = "e008 GAM + target encoding of 5 cols"
CONFIG = {**PARENT_CONFIG, "te_cols": TE_COLS, "te_smoothing": 20}


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS, smoothing=20)
    model = build_model(X_tr).fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
