"""e018 - e017 (GPT-2 token TE) + e016's rounding TE.

Parent: e017. One change: add e016's coarser-rounding TE keys.
Why: separately, tokens gave +0.0004 (5/5) and roundings +0.0002 (4/5) on top of e012. Tokens and
roundings both group nearby values, so they may overlap; this tests whether the gains add up.

Run: uv run python -m experiments.e018_xgb_parts_tok_rounded
"""

import pandas as pd

from common.cv import run_cv
from common.data import basic_features, load_data
from common.features import gpt2_token_keys, number_parts, rounding_keys
from common.models import make_xgb_te_fit_predict, useful_keys
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e012_xgb_te5_parts import PART_COLS, PART_SOURCE_COLS
from experiments.e016_xgb_parts_rounded import STEPS
from experiments.e017_xgb_parts_gpt2tok import TOKEN_SOURCE_COLS

EXP_ID = "e018_xgb_parts_tok_rounded"
DESCRIPTION = "e017 + e016's rounding TE"


def load_features():
    """raw + number parts + GPT-2 token keys + rounding keys. Returns X, y, X_test, splits, key lists."""
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    p_tr, p_te = number_parts(PART_SOURCE_COLS)
    t_tr, t_te = gpt2_token_keys(TOKEN_SOURCE_COLS)
    t_tr = useful_keys(t_tr, X, TOKEN_SOURCE_COLS)
    r_tr, r_te = rounding_keys(X, X_test, STEPS)
    r_tr = useful_keys(r_tr, X, list(STEPS))
    keys = {"part": PART_COLS, "token": list(t_tr.columns), "rounding": list(r_tr.columns)}
    X = pd.concat([X, p_tr, t_tr, r_tr], axis=1)
    X_test = pd.concat([X_test, p_te, t_te[t_tr.columns], r_te[r_tr.columns]], axis=1)
    return X, y, X_test, splits, keys


if __name__ == "__main__":
    X, y, X_test, splits, keys = load_features()
    helper = keys["part"] + keys["token"] + keys["rounding"]
    config = {**XGB_PARAMS, "te_cols": TE_COLS, **{f"{k}_te_cols": v for k, v in keys.items()}}
    run_cv(EXP_ID, DESCRIPTION, make_xgb_te_fit_predict(XGB_PARAMS, TE_COLS + helper, helper), X, y, X_test, splits, config)
