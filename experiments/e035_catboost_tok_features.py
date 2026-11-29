"""e035 - CatBoost (e005's tuned settings) on e017's engineered features.

Parent: e005 (CatBoost tuned by t001, raw features, CV 0.94629). One change: features = e017's
(raw + TE of 5 cols + TE of integer/decimal parts + TE of GPT-2 token keys; helper keys dropped).
Why: every model family that got these features reached ~0.95 (XGBoost, RealMLP, logistic regression),
while CatBoost never had them. CatBoost's symmetric trees and its own ordered statistics for the text
columns make it a different tree model from XGBoost.
Caveat: e005's settings were tuned on raw features (depth 4 then; XGBoost moved from depth 3 to 2 after TE).

TE fitted inside each training fold. Runs on the Mac CPU.

Run: uv run python -m experiments.e035_catboost_tok_features
"""

from common.cv import run_cv
from common.models import make_gbdt_te_fit_predict
from experiments.e005_catboost_tuned import CONFIG as CAT_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e035_catboost_tok_features"
DESCRIPTION = "CatBoost (e005 settings) on e017 features (TE + parts + GPT-2 tokens)"


def make_model(X_tr, seed):
    from catboost import CatBoostClassifier

    cat_cols = [c for c in X_tr.columns if str(X_tr[c].dtype) == "category"]
    return CatBoostClassifier(**CAT_PARAMS, task_type="CPU", thread_count=-1, random_seed=seed, verbose=False,
                              cat_features=cat_cols)


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_gbdt_te_fit_predict(make_model, TE_COLS + helper, helper), X, y, X_test, splits,
           {**CAT_PARAMS, "features": "e017", "helper_te_cols": helper})
