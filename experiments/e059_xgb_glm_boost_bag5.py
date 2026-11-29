"""e059 - e058 (GLM boost: key counts, pair TE in the GLM, public tree settings, 2000 trees) bagged over 5 seeds.

Parent: e058 (CV 0.95114). One change: 5 copies of e058, each with its own seed for the target encodings' inner
folds, the GLM's inner folds and XGBoost's row/column sampling; their logits are averaged.
Why: the same bag gave +0.00008 on 5/5 for e051 (e052), and +0.0001 in the public GLM-boost notebook.

Run: uv run python -m experiments.e059_xgb_glm_boost_bag5
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e049_xgb_glm_boost import glm_logits
from experiments.e057_xgb_glm_boost_public_trees import load_features
from experiments.e058_xgb_glm_boost_2000trees import PARAMS

EXP_ID = "e059_xgb_glm_boost_bag5"
DESCRIPTION = "e058 GLM boost bagged over 5 seeds (encodings, GLM inner folds, trees), logits averaged"
N_SEEDS = 5


def make_fit_predict(te_cols, drop_cols, tree_only, glm_only):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        z_va, z_te = np.zeros(len(X_va)), np.zeros(len(X_test))
        for s in range(N_SEEDS):
            a, b, c = add_target_encoding(X_tr, y_tr, X_va, X_test, te_cols, smoothing=20, seed=s)
            a, b, c = (d.drop(columns=drop_cols) for d in (a, b, c))
            g_cols = [k for k in a.columns if k not in tree_only]
            t_cols = [k for k in a.columns if k not in glm_only]
            g_tr, (g_va, g_te) = glm_logits(a[g_cols], y_tr, [b[g_cols], c[g_cols]], seed + s)
            m = xgb.XGBClassifier(**PARAMS, random_state=seed + s).fit(a[t_cols], y_tr, base_margin=g_tr)
            v = m.predict(b[t_cols], base_margin=g_va, output_margin=True)
            print(f"  seed {s}: {roc_auc_score(y_va, v):.5f}", flush=True)
            z_va += v / N_SEEDS
            z_te += m.predict(c[t_cols], base_margin=g_te, output_margin=True) / N_SEEDS
        sig = lambda v: 1 / (1 + np.exp(-v))
        return sig(z_va), sig(z_te)
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, te_cols, drop_cols, tree_only, glm_only = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(te_cols, drop_cols, tree_only, glm_only), X, y, X_test, splits,
           {**PARAMS, "features": "e056 (e054 + pair TE in GLM)", "te_cols": te_cols, "tree_only": tree_only,
            "glm_only": glm_only, "n_seeds": N_SEEDS, "base_margin": "e031-style GLM logit + pair TE (inner OOF)"})
