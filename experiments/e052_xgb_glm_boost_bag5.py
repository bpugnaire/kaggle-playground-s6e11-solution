"""e052 - e051 (GLM boost, fixed 1000 trees) bagged over 5 seeds.

Parent: e051 (CV 0.95090). One change: 5 copies of e051, each with its own seed for the target encodings'
inner folds, the GLM's inner folds and XGBoost's row/column sampling; their logits are averaged.
Why: the public GLM-boost notebook gained +0.0001 from a 5-seed bag (0.95140 -> 0.95151). Each copy sees the
same rows, so this only averages out the randomness of the encodings and the trees.

Run: uv run python -m experiments.e052_xgb_glm_boost_bag5
"""

import numpy as np

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.features import add_target_encoding
from experiments.e049_xgb_glm_boost import glm_logits
from experiments.e051_xgb_glm_boost_fixed import PARAMS

EXP_ID = "e052_xgb_glm_boost_bag5"
DESCRIPTION = "e051 GLM boost bagged over 5 seeds (encodings, GLM inner folds, trees), logits averaged"
N_SEEDS = 5


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        z_va, z_te = np.zeros(len(X_va)), np.zeros(len(X_test))
        for s in range(N_SEEDS):
            a, b, c = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20, seed=s)
            a, b, c = (d.drop(columns=helper) for d in (a, b, c))
            g_tr, (g_va, g_te) = glm_logits(a, y_tr, [b, c], seed + s)
            m = xgb.XGBClassifier(**PARAMS, random_state=seed + s).fit(a, y_tr, base_margin=g_tr)
            z_va += m.predict(b, base_margin=g_va, output_margin=True) / N_SEEDS
            z_te += m.predict(c, base_margin=g_te, output_margin=True) / N_SEEDS
        sig = lambda v: 1 / (1 + np.exp(-v))
        return sig(z_va), sig(z_te)
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits,
           {**PARAMS, "features": "e017", "helper_te_cols": helper, "n_seeds": N_SEEDS,
            "base_margin": "e031 GLM logit (inner OOF on train)"})
