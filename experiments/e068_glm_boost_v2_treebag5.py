"""e068 - e064 (GLM boost v2: depth-2 XGBoost started from the e062 GLM) with the trees bagged over 5 seeds.

Parent: e064 (CV 0.95156). One change: on top of the SAME GLM margins (fitted once per fold, as in e064), 5 tree
models are trained, each with its own seed for the trees' target encodings (inner folds, normal + pooled) and for
XGBoost's row/column sampling; their margins are averaged. The GLM part is deterministic given its encodings, and
it is the expensive part (6 GLM fits per fold), so only the trees are bagged.
Why: e064 is single-seed with 0.22 weight in s013; e059's 5-seed bag of the old GLM boost gave +0.00017 on 5/5.

Run: uv run python -m experiments.e068_glm_boost_v2_treebag5
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common.cv import run_cv
from common.features import add_pooled_target_encoding, add_target_encoding
from common.glm_design import glm_design
from experiments.e058_xgb_glm_boost_2000trees import PARAMS
from experiments.e064_glm_boost_v2 import load_features

EXP_ID = "e068_glm_boost_v2_treebag5"
DESCRIPTION = "e064 GLM boost v2 with 5 tree seeds (tree TE seeds + XGBoost sampling) on the same GLM margins, averaged"
N_SEEDS = 5


def make_fit_predict(raw, glm_keys, tree_keys, drop, groups):
    pool_cols = [c for cols in groups.values() for c in cols]
    newton = dict(C=1.0, solver="newton-cholesky", tol=1e-6, max_iter=500)

    def tree_inputs(X_tr, y_tr, X_va, X_test, s):
        P = [[], [], []]
        for cols in groups.values():
            a, (b, c) = add_pooled_target_encoding(X_tr[cols].to_numpy(), y_tr,
                                                   [X_va[cols].to_numpy(), X_test[cols].to_numpy()], seed=s)
            for i, arr in enumerate((a, b, c)):
                P[i].append(arr)
        frames = add_target_encoding(X_tr, y_tr, X_va, X_test, tree_keys, smoothing=20, seed=s)
        out = []
        for i, d in enumerate(frames):
            d = d.drop(columns=[c for c in drop + pool_cols if c in d.columns]
                       + [c for c in d.columns if c.startswith("cnt_pair_")])
            te = pd.DataFrame(np.hstack(P[i]), columns=[f"te_{c}" for c in pool_cols], index=d.index)
            out.append(pd.concat([d, te], axis=1))
        return out

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        # the e062 GLM, exactly as e064 (seed = the run seed)
        A, B, T = glm_design(X_tr, y_tr, X_va, X_test, raw, glm_keys, groups, seed)
        z_tr = np.empty(len(A))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(A, y_tr):
            z_tr[b] = LogisticRegression(**newton).fit(A[a], y_tr.iloc[a]).decision_function(A[b])
        glm = LogisticRegression(**newton).fit(A, y_tr)
        z_va, z_te = glm.decision_function(B), glm.decision_function(T)
        m_va, m_te = np.zeros(len(B)), np.zeros(len(T))
        for s in range(N_SEEDS):
            tr, va, te = tree_inputs(X_tr, y_tr, X_va, X_test, seed + s)
            m = xgb.XGBClassifier(**PARAMS, random_state=seed + s).fit(tr, y_tr, base_margin=z_tr)
            v = m.predict(va, base_margin=z_va, output_margin=True)
            print(f"  tree seed {s}: {roc_auc_score(y_va, v):.5f}", flush=True)
            m_va += v / N_SEEDS
            m_te += m.predict(te, base_margin=z_te, output_margin=True) / N_SEEDS
        sig = lambda v: 1 / (1 + np.exp(-v))
        return sig(m_va), sig(m_te)
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, raw, glm_keys, tree_keys, drop, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(raw, glm_keys, tree_keys, drop, groups), X, y, X_test, splits,
           {**PARAMS, "glm": "e062 design (common.glm_design)", "glm_keys": glm_keys, "tree_keys": tree_keys,
            "pooled_groups": groups, "n_tree_seeds": N_SEEDS})
