"""e064 - GLM boost v2: depth-2 XGBoost started from the e062 GLM (our best pure GLM) instead of the old e031-style GLM.

Parent: e058 (GLM boost, one seed, CV 0.95114). One change: the starting score (base_margin) and the trees' inputs.
- base_margin = logit of e062's GLM (reliability terms, 13 pairs, 3 smoothings, pooled tokens; CV 0.95148 alone)
  instead of e031's GLM + pair TEs (~0.9506 alone). Training rows: inner 5-fold out-of-fold GLM; valid/test rows:
  the GLM fitted on all training rows (as e049-e059).
- trees see e063's inputs (raw + TE of e017 keys and digit keys + counts + pooled token TEs and their counts).
Tree settings = e058 (depth 2, lr 0.02, 2000 trees, colsample 0.5, subsample 0.8, mcw 5, lambda 1), one seed.
Why: e059's trees add +0.0008 on top of a 0.9506 GLM; a better starting point (+0.0009) may lift the boosted
model too, and it is a different member for the stack (GLM e062 + trees that correct it).

Run: uv run python -m experiments.e064_glm_boost_v2
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common.cv import run_cv
from common.features import add_pooled_target_encoding, add_target_encoding, count_encoding
from common.glm_design import glm_design
from experiments.e056_xgb_glm_boost_pairs_glm import pair_keys
from experiments.e058_xgb_glm_boost_2000trees import PARAMS
from experiments.e060_glm_rel_pairs_smooth import load_features as load_e060
from experiments.e063_lgbm_pooled_tokens import load_features as load_e063

EXP_ID = "e064_glm_boost_v2"
DESCRIPTION = "depth-2 XGBoost (2000 trees) boosted from the e062 GLM's logit, trees on e063's inputs"


def load_features():
    """e063's frame (raw, e017 + digit keys, counts, pooled codes + counts) + e060's 13 pair keys and their counts."""
    X, y, X_test, splits, tree_keys, helper, groups = load_e063()
    _, _, _, _, raw, glm_keys, _ = load_e060()
    p_tr, p_te = pair_keys(X, X_test)
    X, X_test = pd.concat([X, p_tr], axis=1), pd.concat([X_test, p_te], axis=1)
    X, X_test = count_encoding(X, X_test, list(p_tr.columns))
    return X, y, X_test, splits, raw, glm_keys, tree_keys, helper + list(p_tr.columns), groups


def make_fit_predict(raw, glm_keys, tree_keys, drop, groups):
    pool_cols = [c for cols in groups.values() for c in cols]
    newton = dict(C=1.0, solver="newton-cholesky", tol=1e-6, max_iter=500)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        # 1. the e062 GLM: out-of-fold logits for the training rows, full-fold GLM for valid / test
        A, B, T = glm_design(X_tr, y_tr, X_va, X_test, raw, glm_keys, groups, seed)
        z_tr = np.empty(len(A))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(A, y_tr):
            z_tr[b] = LogisticRegression(**newton).fit(A[a], y_tr.iloc[a]).decision_function(A[b])
        glm = LogisticRegression(**newton).fit(A, y_tr)
        z_va, z_te = glm.decision_function(B), glm.decision_function(T)
        print(f"  GLM alone on valid: {roc_auc_score(y_va, z_va):.5f}", flush=True)
        # 2. the trees' inputs = e063's
        P = [[], [], []]
        for cols in groups.values():
            a, (b, c) = add_pooled_target_encoding(X_tr[cols].to_numpy(), y_tr,
                                                   [X_va[cols].to_numpy(), X_test[cols].to_numpy()], seed=seed)
            for i, arr in enumerate((a, b, c)):
                P[i].append(arr)
        frames = add_target_encoding(X_tr, y_tr, X_va, X_test, tree_keys, smoothing=20, seed=seed)
        out = []
        for i, d in enumerate(frames):
            d = d.drop(columns=[c for c in drop + pool_cols if c in d.columns]
                       + [c for c in d.columns if c.startswith("cnt_pair_")])
            te = pd.DataFrame(np.hstack(P[i]), columns=[f"te_{c}" for c in pool_cols], index=d.index)
            out.append(pd.concat([d, te], axis=1))
        m = xgb.XGBClassifier(**PARAMS, random_state=seed).fit(out[0], y_tr, base_margin=z_tr)
        sig = lambda v: 1 / (1 + np.exp(-v))
        return (sig(m.predict(out[1], base_margin=z_va, output_margin=True)),
                sig(m.predict(out[2], base_margin=z_te, output_margin=True)))
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, raw, glm_keys, tree_keys, drop, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(raw, glm_keys, tree_keys, drop, groups), X, y, X_test, splits,
           {**PARAMS, "glm": "e062 design (common.glm_design)", "glm_keys": glm_keys, "tree_keys": tree_keys,
            "pooled_groups": groups})
