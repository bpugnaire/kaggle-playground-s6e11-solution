"""e058 - e057 with 2000 trees instead of 1000 (lr 0.02).

Parent: e057 (CV 0.95112). One change: n_estimators 1000 -> 2000.
Why: 1000 was picked in e051 as the middle of e049's early-stopping choices (924-1845 trees on a 10% split of the
training rows), when the trees saw fewer inputs. Since e054 they also see the key counts, and e057's settings
(more rows and columns per tree, no gamma / alpha) change how fast they learn. A fixed count keeps it leak-free:
no look at the scored fold.

Run: uv run python -m experiments.e058_xgb_glm_boost_2000trees
"""

from common.cv import run_cv
from experiments.e054_xgb_glm_boost_counts import make_glm_boost
from experiments.e057_xgb_glm_boost_public_trees import PARAMS as E057, load_features

EXP_ID = "e058_xgb_glm_boost_2000trees"
DESCRIPTION = "e057 with 2000 trees (lr 0.02) instead of 1000"
PARAMS = {**E057, "n_estimators": 2000}


if __name__ == "__main__":
    X, y, X_test, splits, te_cols, drop_cols, tree_only, glm_only = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_glm_boost(te_cols, drop_cols, tree_only, glm_only, params=PARAMS),
           X, y, X_test, splits,
           {**PARAMS, "features": "e056 (e054 + pair TE in GLM)", "te_cols": te_cols, "tree_only": tree_only,
            "glm_only": glm_only, "base_margin": "e031-style GLM logit + pair TE (inner OOF on train)"})
