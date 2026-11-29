"""e056 - e054 (GLM boost + key counts) + 13 pair keys target-encoded for the GLM only.

Parent: e054 (CV 0.95103; e055's bigger key table was flat, so it is not carried over). One change: the GLM also
gets the target encoding of 13 column pairs (the pairs megayak's public notebook found by an offline scan), e.g.
merchant_category x merchant_risk_score, is_foreign_transaction x ip_country_mismatch, txn_count x velocity decile.
Float columns marked "q:" enter as deciles (computed on train + test, no labels). The trees do NOT see the pairs.
Why (new reason vs closed pair TE): pair TE was tested as TREE inputs (public: -0.0006, "4-leaf trees already model
the pairs"). A GLM cannot model pairs at all, and our error analysis (eda/07) found the closest miss on exactly
foreign x IP mismatch (914 frauds vs 970 predicted: the additive part double-counts two correlated flags).
Public used a G-test on all labels to keep only useful pairs; we keep all 13 instead (no label use outside the
folds); the TE smoothing and the GLM's L2 penalty handle the weak ones.

Run: uv run python -m experiments.e056_xgb_glm_boost_pairs_glm
"""

import numpy as np
import pandas as pd

from common.cv import run_cv
from common.feature_sets import TE_COLS
from experiments.e051_xgb_glm_boost_fixed import PARAMS
from experiments.e054_xgb_glm_boost_counts import load_features as load_e054, make_glm_boost

EXP_ID = "e056_xgb_glm_boost_pairs_glm"
DESCRIPTION = "e054 + TE of 13 column pairs (megayak's list), GLM only"
PAIRS = [("merchant_category", "merchant_risk_score"), ("is_foreign_transaction", "ip_country_mismatch"),
         ("merchant_category", "q:amount_usd"), ("txn_count_last_24h", "q:velocity_score"),
         ("merchant_category", "customer_age"), ("q:amount_usd", "q:merchant_risk_score"),
         ("q:hours_since_last_txn", "q:velocity_score"), ("customer_age", "q:merchant_risk_score"),
         ("is_new_merchant", "day_of_week"), ("is_ai_generated_scam_attempt", "q:velocity_score"),
         ("customer_age", "card_age_months"), ("time_of_day_hour", "day_of_week"),
         ("txn_count_last_24h", "customer_age")]


def pair_keys(X, X_test):
    """One integer code per pair of values (label-free, train + test together)."""
    both = pd.concat([X, X_test], ignore_index=True)
    col = lambda c: pd.qcut(both[c[2:]], 10, labels=False, duplicates="drop") if c.startswith("q:") else both[c]
    out = {}
    for a, b in PAIRS:
        name = f"pair_{a.removeprefix('q:')}__{b.removeprefix('q:')}"
        out[name] = pd.factorize(col(a).astype(str) + "|" + col(b).astype(str))[0]
    df = pd.DataFrame(out)
    n = len(X)
    return df.iloc[:n].set_index(X.index), df.iloc[n:].set_index(X_test.index)


if __name__ == "__main__":
    X, y, X_test, splits, helper, cnt_cols = load_e054()
    p_tr, p_te = pair_keys(X, X_test)
    X, X_test = pd.concat([X, p_tr], axis=1), pd.concat([X_test, p_te], axis=1)
    pairs = list(p_tr.columns)
    fp = make_glm_boost(TE_COLS + helper + pairs, helper + pairs, tree_only=cnt_cols,
                        glm_only=[f"te_{p}" for p in pairs])
    run_cv(EXP_ID, DESCRIPTION, fp, X, y, X_test, splits,
           {**PARAMS, "features": "e054 + pair TE (GLM only)", "pairs": pairs, "helper_te_cols": helper,
            "tree_only": cnt_cols, "base_margin": "e031-style GLM logit + pair TE (inner OOF on train)"})
