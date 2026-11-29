"""e017 - e012 + target encoding of the GPT-2 tokens of each number.

Parent: e012 (depth-3 XGBoost, raw + TE of 5 cols + TE of integer/decimal parts; LB 0.95115).
One change: tokenise each of the 6 decimal columns as written in the CSV with GPT-2's tokenizer
(" 1269.35" -> " 12","69",".","35") and add the TE of: each token position, each token prefix
(first 2, first 3 tokens), and the number of tokens. Keys that are constant or equal to the exact
value are dropped.
Why: our EDA found GPT-2 fingerprints (e.g. 4-token amounts are 2.57% fraud vs 1.7%). In S6E9, an
LLM-generated Playground, "generator-aware" models using token target rates were among the best single
models (2nd, 6th, 8th, 9th place; research/fe_summary.md, idea 4). If the generator writes a number
token by token while "knowing" the label, each token carries its own share of the signal.
Integer/decimal parts (e012) are a rough version of this; tokens are the generator's actual pieces.

Keys are label-free; TE fitted inside each training fold.

Run: uv run python -m experiments.e017_xgb_parts_gpt2tok
"""

import pandas as pd

from common.cv import run_cv
from common.data import basic_features, load_data
from common.features import gpt2_token_keys, number_parts
from common.models import make_xgb_te_fit_predict, useful_keys
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e012_xgb_te5_parts import PART_COLS, PART_SOURCE_COLS

EXP_ID = "e017_xgb_parts_gpt2tok"
DESCRIPTION = "e012 + TE of GPT-2 token keys (positions, prefixes, count) of 6 decimal cols"
TOKEN_SOURCE_COLS = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km",
                     "merchant_risk_score", "velocity_score"]

if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    p_tr, p_te = number_parts(PART_SOURCE_COLS)
    t_tr, t_te = gpt2_token_keys(TOKEN_SOURCE_COLS)
    t_tr = useful_keys(t_tr, X, TOKEN_SOURCE_COLS)
    t_te = t_te[t_tr.columns]
    print(f"{len(t_tr.columns)} token keys:", {k: t_tr[k].nunique() for k in t_tr.columns})
    X = pd.concat([X, p_tr, t_tr], axis=1)
    X_test = pd.concat([X_test, p_te, t_te], axis=1)
    new = list(t_tr.columns)
    config = {**XGB_PARAMS, "te_cols": TE_COLS, "part_te_cols": PART_COLS, "token_te_cols": new}
    run_cv(EXP_ID, DESCRIPTION, make_xgb_te_fit_predict(XGB_PARAMS, TE_COLS + PART_COLS + new, PART_COLS + new),
           X, y, X_test, splits, config)
