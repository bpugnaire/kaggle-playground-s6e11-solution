"""e031 - plain logistic regression on e017's features (a simple linear model).

Parent: e015 (GAM). One change: no splines. Every input gets ONE weight:
- numeric raw columns: standardised (a straight line per column, no curve);
- text columns and low-cardinality numerics (<= 25 values): one-hot (a weight per value);
- e017's target encodings (5 cols + integer/decimal parts + GPT-2 tokens): turned into log-odds,
  logit(te), so that "adding them up" means combining evidence, as in Bayes' rule.
Why: the depth-1 scan says the signal is nearly additive. If a straight-line model on the encodings
is close to the GAM, the encodings already carry the curves. In S6E9 a ridge logistic regression on
token target rates was one of the best single models (research/fe_summary.md).

TE fitted inside each training fold.

Run: uv run python -m experiments.e031_logreg_tok_features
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

EXP_ID = "e031_logreg_tok_features"
DESCRIPTION = "logistic regression: standardised raw + one-hot + logit(TE of 5 cols, parts, GPT-2 tokens)"
CONFIG = {"model": "LogisticRegression", "C": 1.0, "max_iter": 3000, "onehot_max_unique": 25, "te": "logit"}


def _logit(a):
    a = np.clip(a, 1e-6, 1 - 1e-6)
    return np.log(a / (1 - a))


def build_model(X):
    te = [c for c in X.columns if c.startswith("te_")]
    rest = [c for c in X.columns if c not in te]
    one_hot = [c for c in rest if str(X[c].dtype) == "category" or X[c].nunique() <= CONFIG["onehot_max_unique"]]
    linear = [c for c in rest if c not in one_hot]
    prep = ColumnTransformer([
        ("linear", StandardScaler(), linear),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), one_hot),
        ("te_logit", make_pipeline(FunctionTransformer(_logit), StandardScaler()), te),
    ])
    return make_pipeline(prep, LogisticRegression(C=CONFIG["C"], max_iter=CONFIG["max_iter"]))


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        model = build_model(X_tr).fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits, CONFIG)
