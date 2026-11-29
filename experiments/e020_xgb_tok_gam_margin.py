"""e020 - e017, but XGBoost starts from the GAM's prediction (base_margin) and learns the residual.

Parent: e017. One change: inside each fold, fit e015's GAM (splines + one-hot + TE of 5 cols + part TE)
and pass its logit to XGBoost as base_margin, so the trees only learn what the GAM gets wrong.
- Training rows get GAM logits from an inner 5-fold split (the GAM never scores rows it was fitted on,
  otherwise the trees would see an over-confident starting point); validation and test rows get the
  logit of a GAM fitted on all training rows.
Why: S6E9 8th/9th place: a ridge logistic regression as the starting margin for XGBoost ("residual
boosting") was one of their best models. Our GAM is nearly as good as XGBoost (0.9495 vs 0.9498)
and smooth, so trees on top of it may only need to fix the few interactions (research/fe_summary.md, idea 8).

TE and GAM are fitted inside each training fold only.

Run: uv run python -m experiments.e020_xgb_tok_gam_margin
"""

import os

import numpy as np
from sklearn.model_selection import StratifiedKFold

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e008_gam_splines import build_model
from experiments.e012_xgb_te5_parts import PART_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e020_xgb_tok_gam_margin"
DESCRIPTION = "e017 with e015's GAM logit as XGBoost base_margin (residual boosting)"


def gam_view(X):
    """e015's GAM inputs: raw columns + TE of 5 cols + part TE (no token TE, no helper keys)."""
    return X[[c for c in X.columns if not c.startswith(("tok", "pre", "ntok", "int_", "dec_", "te_tok", "te_pre", "te_ntok"))]]


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))

        g_tr, g_va, g_te = gam_view(X_tr), gam_view(X_va), gam_view(X_test)
        m_tr = np.zeros(len(X_tr))
        for itr, iva in StratifiedKFold(5, shuffle=True, random_state=seed).split(g_tr, y_tr):
            gam = build_model(g_tr).fit(g_tr.iloc[itr], y_tr.iloc[itr])
            m_tr[iva] = gam.decision_function(g_tr.iloc[iva])
        gam = build_model(g_tr).fit(g_tr, y_tr)
        m_va, m_te = gam.decision_function(g_va), gam.decision_function(g_te)

        device = "cuda" if os.environ.get("S6E11_ON_KAGGLE") else "cpu"
        model = xgb.XGBClassifier(**XGB_PARAMS, device=device, random_state=seed)
        model.fit(X_tr, y_tr, base_margin=m_tr)
        return (model.predict_proba(X_va, base_margin=m_va)[:, 1], model.predict_proba(X_test, base_margin=m_te)[:, 1])
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    config = {**XGB_PARAMS, "te_cols": TE_COLS, "helper_te_cols": helper, "base_margin": "e015 GAM, inner 5-fold OOF for train rows"}
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits, config)
