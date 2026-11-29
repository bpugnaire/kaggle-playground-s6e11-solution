"""e060 - pure GLM (no trees): e031's logistic regression + reliability terms + 13 pair TEs + 2 extra smoothings.

Parent: e031 (CV 0.95049). This combines three changes that were each measured on their own in the GLM screen
(eda/12_glm_screen.py, same folds, base = e031's design 0.95055):
  1. reliability terms logit(TE) x standardised log(count) for every encoded key: +0.00029 (5/5). The GLM can then
     trust an encoding more when many rows back it up (a linear model cannot learn this by itself);
  2. TE of the 13 public column pairs (megayak's list, e.g. merchant_category x merchant_risk_score): +0.00024 (5/5).
     A GLM cannot build interactions; the trees can (pairs HURT LightGBM: -0.0004);
  3. the same keys also encoded with smoothing 5 and 100 (next to 20): +0.00012 on top of 1+2. The GLM picks its own
     mix of "trust rare values" / "pull them to the average" per key.
Screen result for the combination: 0.95122 (+0.00067 vs base, 5/5).
Caveat: the 13 pairs were chosen by megayak on ALL training labels (an offline scan), so a part of (2) may be
selection bias; eda/12 has an in-fold selection variant to check this.
Counts use train + test without labels. All encodings inside each fold (inner folds for training rows).
Solver: newton-cholesky (converges fully; lbfgs stops early on this many correlated inputs).

Run: uv run python -m experiments.e060_glm_rel_pairs_smooth
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.cv import run_cv
from common.feature_sets import TE_COLS
from common.features import add_target_encoding, count_encoding
from experiments.e054_xgb_glm_boost_counts import load_features as load_e054
from experiments.e056_xgb_glm_boost_pairs_glm import pair_keys

EXP_ID = "e060_glm_rel_pairs_smooth"
DESCRIPTION = "pure GLM: e031 + reliability terms logit(TE) x log(count) + 13 pair TEs + TE at smoothing 5 and 100"
SMOOTHINGS = (20, 5, 100)
CONFIG = {"model": "LogisticRegression", "C": 1.0, "solver": "newton-cholesky", "tol": 1e-6, "max_iter": 500,
          "onehot_max_unique": 25, "smoothings": SMOOTHINGS}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_features():
    """e054 features (raw + e017 keys + their counts) + 13 pair keys and their counts. Returns
    X, y, X_test, splits, raw columns, encoded keys, helper keys (dropped after encoding)."""
    X, y, X_test, splits, helper, cnt_cols = load_e054()
    raw = [c for c in X.columns if c not in helper and not c.startswith("cnt_")]
    p_tr, p_te = pair_keys(X, X_test)
    X, X_test = pd.concat([X, p_tr], axis=1), pd.concat([X_test, p_te], axis=1)
    pairs = list(p_tr.columns)
    X, X_test = count_encoding(X, X_test, pairs)
    return X, y, X_test, splits, raw, TE_COLS + helper + pairs, helper + pairs


def make_fit_predict(raw, keys):
    def design(parts, fit):
        """parts = dict(df=frame, te={m: frame of TE columns}); fit = scalers fitted on the training rows."""
        d = parts["df"]
        blocks = [fit["lin"].transform(d[fit["lin_cols"]].to_numpy(float)),
                  fit["oh"].transform(d[fit["oh_cols"]].astype(str))]
        L = {m: logit(parts["te"][m].to_numpy(float)) for m in SMOOTHINGS}
        C = (np.log1p(d[[f"cnt_{k}" for k in keys]].to_numpy(float)) - fit["c_mu"]) / fit["c_sd"]
        blocks += [L[m] for m in SMOOTHINGS] + [L[20] * C]
        return np.hstack(blocks)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        te = {}
        for m in SMOOTHINGS:
            a, b, c = add_target_encoding(X_tr[keys], y_tr, X_va[keys], X_test[keys], keys, smoothing=m, seed=seed)
            cols = [f"te_{k}" for k in keys]
            te[m] = (a[cols], b[cols], c[cols])
        one = [c for c in raw if str(X_tr[c].dtype) == "category" or X_tr[c].nunique() <= 25]
        lin = [c for c in raw if c not in one]
        logc = np.log1p(X_tr[[f"cnt_{k}" for k in keys]].to_numpy(float))
        fit = {"lin_cols": lin, "oh_cols": one, "lin": StandardScaler().fit(X_tr[lin].to_numpy(float)),
               "oh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X_tr[one].astype(str)),
               "c_mu": logc.mean(0), "c_sd": logc.std(0) + 1e-9}
        A, B, T = (design({"df": d, "te": {m: te[m][i] for m in SMOOTHINGS}}, fit)
                   for i, d in enumerate((X_tr, X_va, X_test)))
        sc = StandardScaler().fit(A)
        m = LogisticRegression(C=CONFIG["C"], solver="newton-cholesky", tol=CONFIG["tol"],
                               max_iter=CONFIG["max_iter"]).fit(sc.transform(A), y_tr)
        return m.predict_proba(sc.transform(B))[:, 1], m.predict_proba(sc.transform(T))[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, raw, keys, helper = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(raw, keys), X, y, X_test, splits,
           {**CONFIG, "te_keys": keys, "raw": raw})
