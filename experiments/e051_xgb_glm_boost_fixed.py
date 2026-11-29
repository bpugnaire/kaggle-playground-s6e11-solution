"""e051 - e049 (GLM boost) with a fixed number of trees instead of early stopping.

Parent: e049 (CV 0.95072). One change: 1000 trees at lr 0.02 for every fold, trained on ALL training rows,
instead of AUC early stopping on a 10% split of them. In e049 that split was too noisy: fold 4 stopped after
2 trees (= the GLM alone), the others anywhere between 924 and 1845. 1000 = the middle of the good folds.
Depth-2 XGBoost = 4 leaves, like the public "GLM boost" recipe. Everything else as e049 (e043 settings, GLM
logit from e031 as base_margin, inner out-of-fold for the training rows).

Run: uv run python -m experiments.e051_xgb_glm_boost_fixed
"""

import numpy as np

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.features import add_target_encoding
from experiments.e043_xgb_tuned_shallow import PARAMS as XGB
from experiments.e049_xgb_glm_boost import glm_logits

EXP_ID = "e051_xgb_glm_boost_fixed"
DESCRIPTION = "e049 GLM boost with a fixed 1000 trees (lr 0.02) on all training rows, no early stopping"
PARAMS = {**XGB, "n_estimators": 1000, "n_jobs": 8}


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        z_tr, (z_va, z_te) = glm_logits(X_tr, y_tr, [X_va, X_test], seed)
        model = xgb.XGBClassifier(**PARAMS, random_state=seed).fit(X_tr, y_tr, base_margin=z_tr)
        sig = lambda s: 1 / (1 + np.exp(-s))
        return (sig(model.predict(X_va, base_margin=z_va, output_margin=True)),
                sig(model.predict(X_test, base_margin=z_te, output_margin=True)))
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits,
           {**PARAMS, "features": "e017", "helper_te_cols": helper, "base_margin": "e031 GLM logit (inner OOF on train)"})
