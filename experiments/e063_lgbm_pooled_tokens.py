"""e063 - e061 (shallow LightGBM, counts + digit keys) + token encodings POOLED across columns.

Parent: e061 (CV 0.95099). One change: 16 pooled target encodings (one fraud rate per decimal / first decimal digit /
integer's last GPT-2 token, counted over all the columns that write numbers the same way; see e062) and the pooled
row count behind each, as extra tree inputs.
Why: generator-features screen (eda/14_generator_screen.py), shallow LightGBM base: pooled +0.00016 (4/5). On the
GLM the same block gave +0.00026. Cross-column bigrams hurt the trees (-0.0005, like random pairs).
Pooled TE inside each fold (inner folds for the training rows); keys and counts are label-free (train + test).

Run: uv run python -m experiments.e063_lgbm_pooled_tokens
"""

import numpy as np
import pandas as pd

from common.cv import run_cv
from common.features import add_pooled_target_encoding, add_target_encoding, pooled_keys, raw_tokens
from experiments.e061_lgbm_counts_digit import PARAMS, load_features as load_e061

EXP_ID = "e063_lgbm_pooled_tokens"
DESCRIPTION = "e061 shallow LightGBM + 16 pooled token encodings (decimals, 1st decimal, last int token) and their counts"


def load_features():
    X, y, X_test, splits, keys, helper = load_e061()
    n_tr, both, tokens = raw_tokens()
    pk = pooled_keys(both, tokens)
    groups = {g: list(df.columns) for g, df in pk.items()}
    pool = pd.concat(list(pk.values()), axis=1)
    for g, df in pk.items():  # row count of a code over all member columns of its group (label-free)
        n = sum(np.bincount(df[c], minlength=df.to_numpy().max() + 1) for c in df.columns)
        for c in df.columns:
            pool[f"cnt_{c}"] = n[df[c]].astype(np.float32)
    X = pd.concat([X, pool.iloc[:n_tr].set_index(X.index)], axis=1)
    X_test = pd.concat([X_test, pool.iloc[n_tr:].set_index(X_test.index)], axis=1)
    return X, y, X_test, splits, keys, helper, groups


def make_fit_predict(keys, helper, groups):
    pool_cols = [c for cols in groups.values() for c in cols]

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import lightgbm as lgb

        P = [[], [], []]
        for cols in groups.values():
            a, (b, c) = add_pooled_target_encoding(X_tr[cols].to_numpy(), y_tr,
                                                   [X_va[cols].to_numpy(), X_test[cols].to_numpy()], seed=seed)
            for i, arr in enumerate((a, b, c)):
                P[i].append(arr)
        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, keys, smoothing=20, seed=seed)
        out = []
        for i, d in enumerate((X_tr, X_va, X_test)):
            d = d.drop(columns=helper + pool_cols)
            te = pd.DataFrame(np.hstack(P[i]), columns=[f"te_{c}" for c in pool_cols], index=d.index)
            out.append(pd.concat([d, te], axis=1))
        m = lgb.LGBMClassifier(**PARAMS, random_state=seed).fit(out[0], y_tr)
        return m.predict_proba(out[1])[:, 1], m.predict_proba(out[2])[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, keys, helper, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(keys, helper, groups), X, y, X_test, splits,
           {**PARAMS, "te_keys": keys, "helper_te_cols": helper, "pooled_groups": groups})
