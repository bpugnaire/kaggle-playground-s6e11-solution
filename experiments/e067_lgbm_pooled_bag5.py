"""e067 - e063 (shallow LightGBM + counts + digit keys + pooled tokens) bagged over 5 seeds.

Parent: e063 (CV 0.95109). One change: 5 copies of e063, each with its own seed for the target encodings' inner
folds (normal and pooled) and LightGBM's row/column sampling; their logits are averaged.
Why: e063 is a single-seed member with 0.21 weight in s013. Bagging reduces its noise in both the OOF and the test
predictions (e059: 5-seed bag of the GLM boost +0.00017 on 5/5).

Run: uv run python -m experiments.e067_lgbm_pooled_bag5
"""

import numpy as np
import pandas as pd

from common.cv import run_cv
from common.features import add_pooled_target_encoding, add_target_encoding
from experiments.e061_lgbm_counts_digit import PARAMS
from experiments.e063_lgbm_pooled_tokens import load_features

EXP_ID = "e067_lgbm_pooled_bag5"
DESCRIPTION = "e063 shallow LightGBM bagged over 5 seeds (TE inner folds, pooled TE, LightGBM sampling), logits averaged"
N_SEEDS = 5


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def make_fit_predict(keys, helper, groups):
    pool_cols = [c for cols in groups.values() for c in cols]

    def one_seed(X_tr, y_tr, X_va, X_test, s):
        import lightgbm as lgb

        P = [[], [], []]
        for cols in groups.values():
            a, (b, c) = add_pooled_target_encoding(X_tr[cols].to_numpy(), y_tr,
                                                   [X_va[cols].to_numpy(), X_test[cols].to_numpy()], seed=s)
            for i, arr in enumerate((a, b, c)):
                P[i].append(arr)
        frames = add_target_encoding(X_tr, y_tr, X_va, X_test, keys, smoothing=20, seed=s)
        out = []
        for i, d in enumerate(frames):
            d = d.drop(columns=helper + pool_cols)
            te = pd.DataFrame(np.hstack(P[i]), columns=[f"te_{c}" for c in pool_cols], index=d.index)
            out.append(pd.concat([d, te], axis=1))
        m = lgb.LGBMClassifier(**PARAMS, random_state=s).fit(out[0], y_tr)
        return logit(m.predict_proba(out[1])[:, 1]), logit(m.predict_proba(out[2])[:, 1])

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        z_va, z_te = np.zeros(len(X_va)), np.zeros(len(X_test))
        for s in range(N_SEEDS):
            a, b = one_seed(X_tr, y_tr, X_va, X_test, seed + s)
            z_va += a / N_SEEDS
            z_te += b / N_SEEDS
        sig = lambda v: 1 / (1 + np.exp(-v))
        return sig(z_va), sig(z_te)
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, keys, helper, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(keys, helper, groups), X, y, X_test, splits,
           {**PARAMS, "te_keys": keys, "helper_te_cols": helper, "pooled_groups": groups, "n_seeds": N_SEEDS})
