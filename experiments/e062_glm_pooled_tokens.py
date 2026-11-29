"""e062 - e060 (best pure GLM) + token encodings POOLED across columns.

Parent: e060 (CV 0.95120). One change: 16 extra GLM inputs, logit of a pooled target encoding. The generator writes
the decimals of a number (and the integer's last GPT-2 token) the same way whatever the column, so one fraud rate
per code is counted over all the columns of a group together, e.g. "decimals = 35" over the four 2-decimal floats
(amount, hours, distance, balance): a code that is rare in one column borrows the rows of the other columns.
Groups (common.features.pooled_keys): decimals, first decimal digit and integer's last token of the four 2-decimal
floats; decimals and integer's last token of velocity_score + merchant_risk_score.
Why: generator-features screen (eda/14_generator_screen.py) on the e031-style GLM: pooled +0.00026 (4/5). The
other generator idea of that screen, tokens around column boundaries (adjacent-column bigrams), gave nothing
(-0.00004, same as random column pairs -0.00006): no sign that the column ORDER carries extra signal.
Pooled TE inside each fold (inner folds for the training rows), smoothing 20. Keys are label-free (train + test).
The design code is e060's (copied, since e060 must not be edited) with the pooled block added at the end.

Run: uv run python -m experiments.e062_glm_pooled_tokens
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.cv import run_cv
from common.features import add_pooled_target_encoding, add_target_encoding, pooled_keys, raw_tokens
from experiments import e060_glm_rel_pairs_smooth as e060

EXP_ID = "e062_glm_pooled_tokens"
DESCRIPTION = "e060 pure GLM + logit of 16 token encodings pooled across columns (decimals, 1st decimal, last int token)"
SMOOTHINGS = e060.SMOOTHINGS
logit = e060.logit


def load_features():
    X, y, X_test, splits, raw, keys, helper = e060.load_features()
    n_tr, both, tokens = raw_tokens()
    pk = pooled_keys(both, tokens)
    groups = {g: list(df.columns) for g, df in pk.items()}
    pool = pd.concat(list(pk.values()), axis=1)
    X = pd.concat([X, pool.iloc[:n_tr].set_index(X.index)], axis=1)
    X_test = pd.concat([X_test, pool.iloc[n_tr:].set_index(X_test.index)], axis=1)
    return X, y, X_test, splits, raw, keys, groups


def make_fit_predict(raw, keys, groups):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        frames = (X_tr, X_va, X_test)
        # --- e060's design: raw block, logit(TE) at 3 smoothings, reliability terms
        te = {}
        for m in SMOOTHINGS:
            a, b, c = add_target_encoding(X_tr[keys], y_tr, X_va[keys], X_test[keys], keys, smoothing=m, seed=seed)
            cols = [f"te_{k}" for k in keys]
            te[m] = (a[cols], b[cols], c[cols])
        one = [c for c in raw if str(X_tr[c].dtype) == "category" or X_tr[c].nunique() <= 25]
        lin = [c for c in raw if c not in one]
        sc_lin = StandardScaler().fit(X_tr[lin].to_numpy(float))
        oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X_tr[one].astype(str))
        logc_tr = np.log1p(X_tr[[f"cnt_{k}" for k in keys]].to_numpy(float))
        mu, sd = logc_tr.mean(0), logc_tr.std(0) + 1e-9
        # --- the new block: pooled token encodings
        pooled = [[], [], []]
        for cols in groups.values():
            a, (b, c) = add_pooled_target_encoding(X_tr[cols].to_numpy(), y_tr,
                                                   [X_va[cols].to_numpy(), X_test[cols].to_numpy()], seed=seed)
            for i, arr in enumerate((a, b, c)):
                pooled[i].append(arr)

        def design(i):
            d = frames[i]
            L = {m: logit(te[m][i].to_numpy(float)) for m in SMOOTHINGS}
            C = (np.log1p(d[[f"cnt_{k}" for k in keys]].to_numpy(float)) - mu) / sd
            return np.hstack([sc_lin.transform(d[lin].to_numpy(float)), oh.transform(d[one].astype(str))]
                             + [L[m] for m in SMOOTHINGS] + [L[20] * C, logit(np.hstack(pooled[i]).astype(float))])

        A, B, T = design(0), design(1), design(2)
        sc = StandardScaler().fit(A)
        m = LogisticRegression(C=e060.CONFIG["C"], solver="newton-cholesky", tol=e060.CONFIG["tol"],
                               max_iter=e060.CONFIG["max_iter"]).fit(sc.transform(A), y_tr)
        return m.predict_proba(sc.transform(B))[:, 1], m.predict_proba(sc.transform(T))[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, raw, keys, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(raw, keys, groups), X, y, X_test, splits,
           {**e060.CONFIG, "te_keys": keys, "pooled_groups": groups})
