"""e012 - e007 (XGBoost + TE 5 cols) + target encoding of each number's integer and decimal parts.

Parent: e007. One change: for amount_usd, account_balance_usd, hours_since_last_txn,
distance_from_home_km, split the number as written ("61.27" -> 61 and "27") and add the target
encoding of each part separately (8 new te_ columns). The raw parts themselves are not added.
Hypothesis: the generator is GPT-2-like and writes a number in several tokens, roughly integer
part then decimals. If the label influences each step separately, a value-level TE (e007) sees it
only through rare exact values, while the parts are shared by many rows and get reliable rates.
(EDA: amount_usd values written with 4 GPT-2 tokens are 2.57% fraud vs 1.7% overall.)

Parts come from the raw CSV text, no labels. TE fitted inside each training fold.

Run: uv run python -m experiments.e012_xgb_te5_parts
"""

import os

import pandas as pd

from common.cv import run_cv
from common.data import basic_features, load_data
from common.features import add_target_encoding, number_parts
from experiments.e007_xgb_te5 import CONFIG as PARENT_CONFIG
from experiments.e007_xgb_te5 import TE_COLS

EXP_ID = "e012_xgb_te5_parts"
DESCRIPTION = "e007 + TE of integer and decimal parts of 4 numeric cols"
PART_SOURCE_COLS = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"]
PART_COLS = [f"{p}_{c}" for c in PART_SOURCE_COLS for p in ("int", "dec")]
CONFIG = {**PARENT_CONFIG, "part_te_cols": PART_COLS}


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    import xgboost as xgb

    X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + PART_COLS, smoothing=20)
    X_tr, X_va, X_test = (d.drop(columns=PART_COLS) for d in (X_tr, X_va, X_test))
    params = {k: v for k, v in CONFIG.items() if not k.startswith(("te_", "part_"))}
    device = "cuda" if os.environ.get("S6E11_ON_KAGGLE") else "cpu"
    model = xgb.XGBClassifier(**params, device=device, random_state=seed)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    p_tr, p_te = number_parts(PART_SOURCE_COLS)
    X = pd.concat([X.reset_index(drop=True), p_tr], axis=1)
    X_test = pd.concat([X_test.reset_index(drop=True), p_te], axis=1)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
