"""Feature sets used by many experiments, kept in common/ so Kaggle kernels (which only receive
common/ + one script) can build them too.

load_e017_features() = the features of e017 (and e022, e031, e035...): raw columns + integer/decimal
parts of 4 columns + GPT-2 token keys of 6 columns. Same result as
experiments.e019_xgb_tok_catcopies.load_e017_features (checked when this file was added).
"""

import pandas as pd

from common.data import basic_features, load_data
from common.features import gpt2_token_keys, number_parts
from common.models import useful_keys

TE_COLS = ["amount_usd", "hours_since_last_txn", "account_balance_usd", "merchant_risk_score", "customer_age"]
PART_SOURCE_COLS = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"]
PART_COLS = [f"{p}_{c}" for c in PART_SOURCE_COLS for p in ("int", "dec")]
TOKEN_SOURCE_COLS = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km",
                     "merchant_risk_score", "velocity_score"]


def load_e017_features():
    """Returns X, y, X_test, splits, helper. `helper` = the part/token key columns, which exist only to be
    target-encoded (TE them inside each fold, then drop them). TE_COLS are target-encoded too but kept."""
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    p_tr, p_te = number_parts(PART_SOURCE_COLS)
    t_tr, t_te = gpt2_token_keys(TOKEN_SOURCE_COLS)
    t_tr = useful_keys(t_tr, X, TOKEN_SOURCE_COLS)
    X = pd.concat([X, p_tr, t_tr], axis=1)
    X_test = pd.concat([X_test, p_te, t_te[t_tr.columns]], axis=1)
    return X, y, X_test, splits, PART_COLS + list(t_tr.columns)
