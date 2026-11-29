"""e054 - e051 (GLM boost) + the row count behind every target-encoded key, as tree-only inputs.

Parent: e051 (CV 0.95090). One change: for every key we target-encode (the 5 TE columns, the int/dec parts and the
GPT-2 token keys), add cnt_<key> = how many rows of train + test share that key. Only the trees see the counts;
the GLM is exactly e051's.
Why (new reason vs the closed count encoding, e011): there the counts were a feature for a plain XGBoost and added
noise. In a GLM boost the trees correct the GLM, and the GLM trusts an encoding the same whether it rests on 4 rows
or 40,000. With the count next to it, a tree can learn "this encoding is based on few rows, pull it back". The
public GLM-boost notebooks (megayak, goodpjw2008 Part 6) give their trees the count of every key; their trees add
+0.0009 on top of the GLM, ours only +0.0004.

Counts use train + test WITHOUT labels (allowed: no target involved). Encodings as e051 (inside each fold).

Run: uv run python -m experiments.e054_xgb_glm_boost_counts
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.features import add_target_encoding, count_encoding
from experiments.e049_xgb_glm_boost import glm_logits
from experiments.e051_xgb_glm_boost_fixed import PARAMS

EXP_ID = "e054_xgb_glm_boost_counts"
DESCRIPTION = "e051 + row count (train+test) of every target-encoded key, trees only"


def make_glm_boost(te_cols, drop_cols, tree_only=(), glm_only=(), params=PARAMS, smoothing=20):
    """GLM boost as e051, with control over who sees what:
    te_cols are target-encoded (in-fold), drop_cols are removed after encoding (helper keys),
    tree_only columns are hidden from the GLM, glm_only columns are hidden from the trees."""
    tree_only, glm_only = list(tree_only), list(glm_only)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, te_cols, smoothing=smoothing)
        X_tr, X_va, X_test = (d.drop(columns=drop_cols) for d in (X_tr, X_va, X_test))
        g_cols = [c for c in X_tr.columns if c not in tree_only]
        t_cols = [c for c in X_tr.columns if c not in glm_only]
        z_tr, (z_va, z_te) = glm_logits(X_tr[g_cols], y_tr, [X_va[g_cols], X_test[g_cols]], seed)
        print(f"  GLM alone on valid: AUC {roc_auc_score(y_va, z_va):.5f}", flush=True)
        model = xgb.XGBClassifier(**params, random_state=seed).fit(X_tr[t_cols], y_tr, base_margin=z_tr)
        sig = lambda s: 1 / (1 + np.exp(-s))
        return (sig(model.predict(X_va[t_cols], base_margin=z_va, output_margin=True)),
                sig(model.predict(X_test[t_cols], base_margin=z_te, output_margin=True)))
    return fit_predict


def load_features():
    """e017 features + cnt_<key> for every key that e051 target-encodes."""
    X, y, X_test, splits, helper = load_e017_features()
    keys = TE_COLS + helper
    X, X_test = count_encoding(X, X_test, keys)
    return X, y, X_test, splits, helper, [f"cnt_{k}" for k in keys]


if __name__ == "__main__":
    X, y, X_test, splits, helper, cnt_cols = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_glm_boost(TE_COLS + helper, helper, tree_only=cnt_cols), X, y, X_test, splits,
           {**PARAMS, "features": "e017 + counts", "helper_te_cols": helper, "tree_only": cnt_cols,
            "base_margin": "e031 GLM logit (inner OOF on train)"})
