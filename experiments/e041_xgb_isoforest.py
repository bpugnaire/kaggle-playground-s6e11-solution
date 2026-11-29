"""e041 - e017 + an unsupervised "how unusual is this row" score (isolation forest).

Parent: e017 (CV 0.95022). One change: 2 new columns from IsolationForests fitted WITHOUT labels on
train + test features together (allowed: test features, no labels):
- iso_all: on all raw columns (numerics + one-hot categoricals/flags);
- iso_quiet: the same without the "loud" fraud flags (cvv retries, mismatches, VPN, foreign, new
  merchant, AI scam, auth method), so it measures oddness in the ordinary-looking columns.
Why: quiet frauds have no loud flag (eda/07); they might be "slightly odd everywhere". An isolation
forest scores a row by how few random splits isolate it, i.e. how far it is from the bulk.

Run: uv run python -m experiments.e041_xgb_isoforest
"""

import pandas as pd
from sklearn.ensemble import IsolationForest

from common.cv import run_cv
from common.models import make_xgb_te_fit_predict
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e041_xgb_isoforest"
DESCRIPTION = "e017 + isolation-forest outlier scores (all cols / without loud flags), label-free"
RAW = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes", "merchant_category", "card_type", "auth_method", "channel",
       "device_type", "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
       "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
LOUD = ["cvv_retry_count", "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt", "auth_method"]
ISO = {"n_estimators": 300, "max_samples": 512, "random_state": 0, "n_jobs": -1}


def iso_scores(X, X_test):
    a = pd.concat([X[RAW], X_test[RAW]], ignore_index=True)
    out = pd.DataFrame(index=a.index)
    for name, cols in (("iso_all", RAW), ("iso_quiet", [c for c in RAW if c not in LOUD])):
        M = pd.get_dummies(a[cols].astype({c: "category" for c in cols if a[c].dtype == bool}), dtype=float)
        out[name] = IsolationForest(**ISO).fit(M).score_samples(M)
    n = len(X)
    return out.iloc[:n].set_index(X.index), out.iloc[n:].set_index(X_test.index)


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    f_tr, f_te = iso_scores(X, X_test)
    print("rank corr iso vs is_fraud:", f_tr.corrwith(y, method="spearman").round(4).to_dict(), flush=True)
    X, X_test = pd.concat([X, f_tr], axis=1), pd.concat([X_test, f_te], axis=1)
    config = {**XGB_PARAMS, "te_cols": TE_COLS, "helper_te_cols": helper, "isoforest": ISO, "loud_cols": LOUD}
    run_cv(EXP_ID, DESCRIPTION, make_xgb_te_fit_predict(XGB_PARAMS, TE_COLS + helper, helper), X, y, X_test, splits, config)
