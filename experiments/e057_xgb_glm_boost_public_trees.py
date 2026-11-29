"""e057 - e056 (GLM boost + key counts + pair TE in the GLM) with the public GLM-boost tree settings.

Parent: e056 (CV 0.95108). One change: the XGBoost settings. e043's tuned values (colsample 0.28, subsample 0.61,
min_child_weight 0.65, alpha 2.2, gamma 0.25, lambda 0.30) -> the public GLM-boost XGBoost's (goodpjw2008 Part 6:
colsample 0.5, subsample 0.8, min_child_weight 5, lambda 1, no alpha / gamma). Depth 2, lr 0.02, 1000 trees kept.
Why: e043's settings were tuned for a plain XGBoost on e017's features (t003). Since e054 the trees see 41 more
columns (the counts), so colsample 0.28 shows each tree far fewer encodings than before, and the trees now learn a
residual on top of the GLM, not the whole signal.

Run: uv run python -m experiments.e057_xgb_glm_boost_public_trees
"""

import pandas as pd

from common.cv import run_cv
from common.feature_sets import TE_COLS
from experiments.e051_xgb_glm_boost_fixed import PARAMS as E051
from experiments.e054_xgb_glm_boost_counts import load_features as load_e054, make_glm_boost
from experiments.e056_xgb_glm_boost_pairs_glm import pair_keys

EXP_ID = "e057_xgb_glm_boost_public_trees"
DESCRIPTION = "e056 with public GLM-boost tree settings (colsample 0.5, subsample 0.8, mcw 5, lambda 1, no alpha/gamma)"
PARAMS = {"max_depth": 2, "learning_rate": 0.02, "n_estimators": 1000, "subsample": 0.8, "colsample_bytree": 0.5,
          "min_child_weight": 5, "reg_lambda": 1.0, "max_bin": 256, "tree_method": "hist",
          "enable_categorical": True, "n_jobs": E051["n_jobs"]}


def load_features():
    """e056's inputs: e054 features + pair keys. Returns X, y, X_test, splits, te_cols, drop_cols, tree_only, glm_only."""
    X, y, X_test, splits, helper, cnt_cols = load_e054()
    p_tr, p_te = pair_keys(X, X_test)
    X, X_test = pd.concat([X, p_tr], axis=1), pd.concat([X_test, p_te], axis=1)
    pairs = list(p_tr.columns)
    return X, y, X_test, splits, TE_COLS + helper + pairs, helper + pairs, cnt_cols, [f"te_{p}" for p in pairs]


if __name__ == "__main__":
    X, y, X_test, splits, te_cols, drop_cols, tree_only, glm_only = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_glm_boost(te_cols, drop_cols, tree_only, glm_only, params=PARAMS),
           X, y, X_test, splits,
           {**PARAMS, "features": "e056 (e054 + pair TE in GLM)", "te_cols": te_cols, "tree_only": tree_only,
            "glm_only": glm_only, "base_margin": "e031-style GLM logit + pair TE (inner OOF on train)"})
