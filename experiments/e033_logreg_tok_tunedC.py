"""e033 - e031 (logistic regression on e017 features) with the regularisation strength C tuned per fold.

Parent: e031 (C=1). One change: LogisticRegressionCV picks C from [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
by 3-fold ROC AUC INSIDE each training fold (the scored fold never influences the choice).
Smaller C = stronger L2 penalty = weights pulled towards 0 (safer with many correlated encodings);
larger C = weights follow the data more closely.

Run: uv run python -m experiments.e033_logreg_tok_tunedC
"""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features
from experiments.e031_logreg_tok_features import _logit

EXP_ID = "e033_logreg_tok_tunedC"
DESCRIPTION = "e031 with C chosen per fold by inner 3-fold CV"
CS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
CONFIG = {"model": "LogisticRegressionCV", "Cs": CS, "inner_cv": 3, "scoring": "roc_auc", "max_iter": 3000,
          "onehot_max_unique": 25, "te": "logit"}


def build_model(X, seed):
    te = [c for c in X.columns if c.startswith("te_")]
    rest = [c for c in X.columns if c not in te]
    one_hot = [c for c in rest if str(X[c].dtype) == "category" or X[c].nunique() <= CONFIG["onehot_max_unique"]]
    linear = [c for c in rest if c not in one_hot]
    prep = ColumnTransformer([
        ("linear", StandardScaler(), linear),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), one_hot),
        ("te_logit", make_pipeline(FunctionTransformer(_logit), StandardScaler()), te),
    ])
    lr = LogisticRegressionCV(Cs=CS, cv=3, scoring="roc_auc", max_iter=CONFIG["max_iter"], random_state=seed, n_jobs=-1)
    return make_pipeline(prep, lr)


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        model = build_model(X_tr, seed).fit(X_tr, y_tr)
        print(f"  chosen C = {model[-1].C_[0]}", flush=True)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits, CONFIG)
