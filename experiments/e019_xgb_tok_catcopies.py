"""e019 - e017 + categorical copies of the medium-cardinality numeric columns.

Parent: e017. One change: add cat_<col> = the same values as a pandas category, NEXT TO the numeric
column (which stays), for hours_since_last_txn, distance_from_home_km, velocity_score,
merchant_risk_score, customer_age, card_age_months (49 to 4,365 distinct values; amount and balance
have 13k-43k values and are left out).
Why: S6E8 14th place: numeric + exact-value categorical copies moved LightGBM +0.0033, while replacing
the numeric column by a category hurt. Our FE screen's age_as_cat *replaced* the column (-0.001), so
this is a new reason to retry (plan.md Closed ideas). XGBoost then splits categories by partitioning
them, a different view from the TE columns.

Uses no labels for the copies.

Run: uv run python -m experiments.e019_xgb_tok_catcopies
"""

import pandas as pd

from common.cv import run_cv
from common.models import make_xgb_te_fit_predict
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e018_xgb_parts_tok_rounded import load_features

EXP_ID = "e019_xgb_tok_catcopies"
DESCRIPTION = "e017 + categorical copies of 6 medium-cardinality numeric cols"
COPY_COLS = ["hours_since_last_txn", "distance_from_home_km", "velocity_score", "merchant_risk_score",
             "customer_age", "card_age_months"]


def load_e017_features():
    X, y, X_test, splits, keys = load_features()
    X, X_test = X.drop(columns=keys["rounding"]), X_test.drop(columns=keys["rounding"])
    return X, y, X_test, splits, keys["part"] + keys["token"]


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    for c in COPY_COLS:
        # XGBoost needs integer or string categories, so map each distinct value to an integer code
        codes = {v: i for i, v in enumerate(sorted(set(X[c]) | set(X_test[c])))}
        X[f"cat_{c}"] = pd.Categorical(X[c].map(codes), categories=range(len(codes)))
        X_test[f"cat_{c}"] = pd.Categorical(X_test[c].map(codes), categories=range(len(codes)))
    config = {**XGB_PARAMS, "te_cols": TE_COLS, "helper_te_cols": helper, "cat_copy_cols": COPY_COLS}
    run_cv(EXP_ID, DESCRIPTION, make_xgb_te_fit_predict(XGB_PARAMS, TE_COLS + helper, helper), X, y, X_test, splits, config)
