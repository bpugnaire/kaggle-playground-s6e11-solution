"""e055 - e054 (GLM boost + key counts) with the public notebooks' full key table.

Parent: e054 (CV 0.95103). One change: more keys get target-encoded (and, like every key since e054, counted for
the trees):
- the exact value of ALL 24 raw columns (e054: 5 columns);
- digit keys of the 6 float columns: int(x/10) (integer part without its last digit), the first one and first two
  digits of the integer part (with its length, so "4" and "40" differ), and int(10x) for the 2-decimal columns;
  velocity_score and merchant_risk_score (1 decimal) get int(x) and their decimal digit instead (int(10x) would be
  the exact value). The 2-decimal columns already have int(x) and the decimals as e012's parts.
Why (new reason vs closed e018 "rounding TE on top of tokens"): e018 tested roundings as extra TREE inputs on a plain
XGBoost. In the public GLM boost (goodpjw2008 Part 3) these keys "lift every model family by 0.0008-0.0017" because
the GLM adds up the evidence of every key, so a rare value borrows strength from its coarser keys.
New keys are label-free (built from train + test values); encodings inside each fold as before.

Run: uv run python -m experiments.e055_xgb_glm_boost_allkeys
"""

import numpy as np
import pandas as pd

from common.cv import run_cv
from common.feature_sets import TE_COLS
from common.features import count_encoding
from experiments.e051_xgb_glm_boost_fixed import PARAMS
from experiments.e054_xgb_glm_boost_counts import load_features as load_e054, make_glm_boost

EXP_ID = "e055_xgb_glm_boost_allkeys"
DESCRIPTION = "e054 + TE (and counts) of all 24 raw columns and digit keys of the 6 floats (int/10, int*10, leading digits)"
FLOATS_2DEC = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
FLOATS_1DEC = ["velocity_score", "merchant_risk_score"]


def digit_keys(X, X_test):
    """Label-free digit keys of the float columns, computed on train + test together."""
    both = pd.concat([X[FLOATS_2DEC + FLOATS_1DEC], X_test[FLOATS_2DEC + FLOATS_1DEC]], ignore_index=True)
    out = {}
    for c in FLOATS_2DEC + FLOATS_1DEC:
        x = both[c].to_numpy(dtype=float)
        i = np.floor(x + 1e-9).astype(np.int64)
        s = pd.Series(i).astype(str)
        out[f"ten_{c}"] = np.floor(x / 10 + 1e-9).astype(np.int64)
        out[f"l1_{c}"] = (s.str.len() * 10 + s.str[0].astype(int)).to_numpy()
        out[f"l2_{c}"] = (s.str.len() * 100 + s.str[:2].astype(int)).to_numpy()
        if c in FLOATS_2DEC:
            out[f"x10_{c}"] = np.floor(x * 10 + 1e-6).astype(np.int64)
        else:
            out[f"int_{c}"] = i
            out[f"d1_{c}"] = np.round(x * 10).astype(np.int64) % 10
    df = pd.DataFrame(out)
    n = len(X)
    return df.iloc[:n].set_index(X.index), df.iloc[n:].set_index(X_test.index)


def load_features():
    """e054 features + digit keys; returns the TE columns, the helper keys (dropped after encoding) and the
    count columns (tree only)."""
    X, y, X_test, splits, helper, cnt_cols = load_e054()
    raw_cols = [c for c in X.columns if c not in helper and not c.startswith("cnt_")]
    d_tr, d_te = digit_keys(X, X_test)
    X, X_test = pd.concat([X, d_tr], axis=1), pd.concat([X_test, d_te], axis=1)
    helper = helper + list(d_tr.columns)
    new_keys = [c for c in raw_cols if c not in TE_COLS] + list(d_tr.columns)
    X, X_test = count_encoding(X, X_test, new_keys)
    cnt_cols = cnt_cols + [f"cnt_{k}" for k in new_keys]
    te_cols = raw_cols + [c for c in helper]
    return X, y, X_test, splits, te_cols, helper, cnt_cols


if __name__ == "__main__":
    X, y, X_test, splits, te_cols, helper, cnt_cols = load_features()
    print(f"{len(te_cols)} encoded keys, {len(cnt_cols)} count columns")
    run_cv(EXP_ID, DESCRIPTION, make_glm_boost(te_cols, helper, tree_only=cnt_cols), X, y, X_test, splits,
           {**PARAMS, "features": "e054 + all raw cols + digit keys", "te_cols": te_cols, "helper_te_cols": helper,
            "tree_only": cnt_cols, "base_margin": "e031-style GLM logit (inner OOF on train)"})
