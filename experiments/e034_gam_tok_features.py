"""e034 - e015 (GAM + TE of 5 cols + part TE) + TE of the GPT-2 token keys.

Parent: e015. One change: add e017's GPT-2 token encodings (each gets its own spline curve).
Why: tokens gave XGBoost +0.0004 (e017 vs e012) and the plain logistic regression with tokens (e031)
beat this GAM by +0.0010, so the GAM is probably missing the token signal.

Run: uv run python -m experiments.e034_gam_tok_features
"""

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e008_gam_splines import build_model
from experiments.e015_gam_te5_parts import CONFIG as PARENT_CONFIG
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e034_gam_tok_features"
DESCRIPTION = "e015 GAM + TE of GPT-2 token keys"


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        model = build_model(X_tr).fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits, {**PARENT_CONFIG, "token_te_cols": helper})
