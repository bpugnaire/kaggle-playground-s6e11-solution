"""e016 - e012 + target encoding of coarser roundings of the numeric columns.

Parent: e012 (depth-3 XGBoost, raw + TE of 5 cols + TE of integer/decimal parts; LB 0.95115).
One change: add TE of keys = floor(value / step) at coarser steps (amount $10/$100, balance $100/$1000,
hours 0.1 h, distance 0.1/10 km, merchant risk 1/5, velocity 1/5).
Why: S6E9 3rd/8th/9th place: target encoding the same number at several granularities helped, because a
fraud rate per *exact* value is noisy for rare values, while nearby values grouped together give a
smoother, better-estimated rate (research/fe_summary.md, idea 2).

Keys are label-free; TE fitted inside each training fold.

Run: uv run python -m experiments.e016_xgb_parts_rounded
"""

import pandas as pd

from common.cv import run_cv
from common.data import basic_features, load_data
from common.features import number_parts, rounding_keys
from common.models import make_xgb_te_fit_predict, useful_keys
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e012_xgb_te5_parts import PART_COLS, PART_SOURCE_COLS

EXP_ID = "e016_xgb_parts_rounded"
DESCRIPTION = "e012 + TE of coarser roundings (2 steps per numeric col)"
STEPS = {
    "amount_usd": [10, 100],
    "account_balance_usd": [100, 1000],
    "hours_since_last_txn": [0.1],
    "distance_from_home_km": [0.1, 10],
    "merchant_risk_score": [1, 5],
    "velocity_score": [1, 5],
}

if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    p_tr, p_te = number_parts(PART_SOURCE_COLS)
    r_tr, r_te = rounding_keys(X, X_test, STEPS)
    r_tr = useful_keys(r_tr, X, list(STEPS))
    r_te = r_te[r_tr.columns]
    print("rounding keys:", {k: r_tr[k].nunique() for k in r_tr.columns})
    X = pd.concat([X, p_tr, r_tr], axis=1)
    X_test = pd.concat([X_test, p_te, r_te], axis=1)
    new = list(r_tr.columns)
    config = {**XGB_PARAMS, "te_cols": TE_COLS, "part_te_cols": PART_COLS, "rounding_te_cols": new}
    run_cv(EXP_ID, DESCRIPTION, make_xgb_te_fit_predict(XGB_PARAMS, TE_COLS + PART_COLS + new, PART_COLS + new),
           X, y, X_test, splits, config)
