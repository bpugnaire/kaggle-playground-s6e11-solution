"""e037 - e031 (logistic regression) + a sparse one-hot weight for every exact value and token key.

Parent: e031 (CV 0.95049). One change: add a sparse one-hot block next to e031's inputs:
- every raw numeric column (exact value, e.g. customer_age = 37, velocity_score = 33.4);
- every number-part / GPT-2 token key that e031 only saw through its target encoding.
Values seen fewer than MIN_FREQ times in the training fold share one "rare" column.
Why: a target encoding gives each value its fraud rate measured ALONE, so when two keys carry the same
evidence (e.g. tok0_amount and int_amount) the model counts it twice and can only rescale the whole
column. One-hot weights are fitted JOINTLY, so each value only gets the evidence the others don't
already give, with L2 (C) shrinking rare values towards 0, like the TE's smoothing. This is the S6E9
"GLM on token rates" idea (research/simple_models.md). It also gives exact-value weights to the
integer columns (card_age_months, txn_count...), which have no part/token keys.

The one-hot columns are multiplied by SPARSE_SCALE, which gives their weights a stronger L2 penalty
(effective C = C * SPARSE_SCALE^2) while the dense inputs keep e031's C=1: p007/p008 showed that one
shared C cannot suit both (best shared C 0.01: 0.95319 vs e031 0.95348 on the same split).
SPARSE_SCALE is chosen in p009 on an 80/20 split of fold 0's TRAINING rows. One-hot categories and TE
are fitted inside each training fold. No test labels used.

Run: uv run python -m experiments.e037_logreg_sparse_onehot
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features
from experiments.e031_logreg_tok_features import _logit

EXP_ID = "e037_logreg_sparse_onehot"
DESCRIPTION = "e031 + sparse one-hot of every exact numeric value and part/token key"
MIN_FREQ = 20
C = 1.0  # as e031 for the dense inputs
SPARSE_SCALE = 0.1  # from p009, updated before the run
CONFIG = {"model": "LogisticRegression", "C": C, "max_iter": 3000, "onehot_max_unique": 25, "te": "logit",
          "sparse_onehot": "raw numeric + part/token keys", "min_frequency": MIN_FREQ,
          "sparse_scale": SPARSE_SCALE}


def sparse_cols(X, helper):
    numeric = [c for c in X.columns if c not in helper and not c.startswith("te_")
               and str(X[c].dtype) != "category" and X[c].nunique() > 2]
    return numeric + list(helper)


def build_model(X, helper, c=C, scale=SPARSE_SCALE):
    te = [col for col in X.columns if col.startswith("te_")]
    rest = [col for col in X.columns if col not in te and col not in helper]
    one_hot = [col for col in rest if str(X[col].dtype) == "category" or X[col].nunique() <= CONFIG["onehot_max_unique"]]
    linear = [col for col in rest if col not in one_hot]
    prep = ColumnTransformer([
        ("linear", StandardScaler(), linear),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), one_hot),
        ("te_logit", make_pipeline(FunctionTransformer(_logit), StandardScaler()), te),
        ("sparse", make_pipeline(OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_FREQ),
                                FunctionTransformer(lambda m: m * scale, accept_sparse=True)), sparse_cols(X, helper)),
    ], sparse_threshold=1.0)
    return make_pipeline(prep, LogisticRegression(C=c, max_iter=CONFIG["max_iter"]))


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        model = build_model(X_tr, helper).fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits, CONFIG)
