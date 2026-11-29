"""The design matrix of our best pure GLM (e062), as a reusable function.

Same logic as experiments/e062_glm_pooled_tokens.py (copied there because experiments that already ran are never
edited): standardised raw numbers + one-hot of low-cardinality columns + logit(TE) of `keys` at smoothings 20/5/100
+ reliability terms logit(TE_20) x standardised log(count) + logit of the pooled token encodings.
All target encodings are fitted on the training rows only (inner folds for the training rows themselves).
"""

import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.features import (add_pooled_target_encoding, add_pooled_target_encoding_soft, add_target_encoding,
                             add_target_encoding_soft)

SMOOTHINGS = (20, 5, 100)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def glm_design(X_tr, y_tr, X_va, X_test, raw, keys, groups, seed, p_test=None):
    """Returns standardised (A, B, T) = design matrices of the training, validation and test rows.
    keys: target-encoded keys (each needs a cnt_<key> column); groups: {name: [columns]} of pooled keys.
    p_test: optional predicted probabilities of the test rows; if given, every encoding also counts the test
    rows with these soft labels (add_target_encoding_soft). Default None = e062's design exactly."""
    frames = (X_tr, X_va, X_test)
    te = {}
    for m in SMOOTHINGS:
        if p_test is None:
            a, b, c = add_target_encoding(X_tr[keys], y_tr, X_va[keys], X_test[keys], keys, smoothing=m, seed=seed)
        else:
            a, b, c = add_target_encoding_soft(X_tr[keys], y_tr, X_va[keys], X_test[keys], keys, p_test,
                                               smoothing=m, seed=seed)
        cols = [f"te_{k}" for k in keys]
        te[m] = (a[cols], b[cols], c[cols])
    one = [c for c in raw if str(X_tr[c].dtype) == "category" or X_tr[c].nunique() <= 25]
    lin = [c for c in raw if c not in one]
    sc_lin = StandardScaler().fit(X_tr[lin].to_numpy(float))
    oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X_tr[one].astype(str))
    logc_tr = np.log1p(X_tr[[f"cnt_{k}" for k in keys]].to_numpy(float))
    mu, sd = logc_tr.mean(0), logc_tr.std(0) + 1e-9
    pooled = [[], [], []]
    for cols in groups.values():
        if p_test is None:
            a, (b, c) = add_pooled_target_encoding(X_tr[cols].to_numpy(), y_tr,
                                                   [X_va[cols].to_numpy(), X_test[cols].to_numpy()], seed=seed)
        else:
            a, b, c = add_pooled_target_encoding_soft(X_tr[cols].to_numpy(), y_tr, X_va[cols].to_numpy(),
                                                      X_test[cols].to_numpy(), p_test, seed=seed)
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
    return sc.transform(A), sc.transform(B), sc.transform(T)
