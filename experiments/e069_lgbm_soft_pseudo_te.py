"""e069 - e063 (shallow LightGBM + pooled tokens) with SOFT pseudo-labels inside every target encoding.

Parent: e063 (CV 0.95109). One change, the tree version of e066: pass 1 = e063 on this fold's training rows,
predicting the test rows; pass 2 rebuilds every target encoding (exact values, parts, tokens, digit keys, pooled
tokens) with the test rows counted at soft label = their pass-1 probability, then refits the same LightGBM.
Why: in s013 the members that use the test rows (e066 soft pseudo-labels: top weight 0.34; e042 hard pseudo-labels)
brought the diversity the stack needed. e066 was worse alone (-0.00011) but the most different member; a tree
version may be just as different from e063 / e064 and add to the stack.
No leakage: pass 1 sees only the fold's training labels; the scored fold is never soft-labelled; a test row's own
soft label is removed from its own encoding.

Run: uv run python -m experiments.e069_lgbm_soft_pseudo_te
"""

import numpy as np
import pandas as pd

from common.cv import run_cv
from common.features import add_pooled_target_encoding_soft, add_target_encoding_soft
from experiments.e061_lgbm_counts_digit import PARAMS
from experiments.e063_lgbm_pooled_tokens import load_features, make_fit_predict as make_e063

EXP_ID = "e069_lgbm_soft_pseudo_te"
DESCRIPTION = "e063 LightGBM, 2 passes: test rows enter every target encoding with soft labels = pass-1 probabilities"


def make_fit_predict(keys, helper, groups):
    pass1 = make_e063(keys, helper, groups)
    pool_cols = [c for cols in groups.values() for c in cols]

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import lightgbm as lgb

        _, p_test = pass1(X_tr, y_tr, X_va, y_va, X_test, seed)
        P = [[], [], []]
        for cols in groups.values():
            a, b, c = add_pooled_target_encoding_soft(X_tr[cols].to_numpy(), y_tr, X_va[cols].to_numpy(),
                                                      X_test[cols].to_numpy(), p_test, seed=seed)
            for i, arr in enumerate((a, b, c)):
                P[i].append(arr)
        frames = add_target_encoding_soft(X_tr, y_tr, X_va, X_test, keys, p_test, smoothing=20, seed=seed)
        out = []
        for i, d in enumerate(frames):
            d = d.drop(columns=helper + pool_cols)
            te = pd.DataFrame(np.hstack(P[i]), columns=[f"te_{c}" for c in pool_cols], index=d.index)
            out.append(pd.concat([d, te], axis=1))
        m = lgb.LGBMClassifier(**PARAMS, random_state=seed).fit(out[0], y_tr)
        return m.predict_proba(out[1])[:, 1], m.predict_proba(out[2])[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, keys, helper, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(keys, helper, groups), X, y, X_test, splits,
           {**PARAMS, "te_keys": keys, "pooled_groups": groups, "soft_pseudo_labels": "test rows, pass-1 e063"})
