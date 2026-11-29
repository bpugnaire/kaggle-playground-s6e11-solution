"""e004 - XGBoost with settings tuned by t001, raw features.

Parent: e001 (same features, different GBDT library + tuned settings).
Hypothesis: t001 found shallow trees (depth 3) work best (inner AUC 0.95169 vs ~0.950
for LightGBM-like settings). A tuned XGBoost should beat e001's CV 0.94548 and be a
strong ensemble member.

Settings come from artifacts/t001_tune_gbdt/xgb_best_params.json (tuned on fold 0's
training rows only). No early stopping on the scored fold: a fixed tree count =
best_iteration (907) x ~1.2, because each fold model trains on all 4 training folds
instead of the 80% used while tuning.

Run on Kaggle: uv run python -m common.kaggle_kernel push experiments/e004_xgb_tuned.py
"""

from common.cv import run_cv
from common.data import basic_features, load_data

KAGGLE_PIP = ["xgboost==3.4.1"]
KAGGLE_GPU = "NvidiaTeslaT4"

EXP_ID = "e004_xgb_tuned"
DESCRIPTION = "XGBoost tuned (t001), raw features, fixed 1100 trees"
CONFIG = {
    "n_estimators": 1100,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_child_weight": 5.672080176446556,
    "subsample": 0.7653388598325903,
    "colsample_bytree": 0.957655893846323,
    "reg_lambda": 0.004590511054773704,
    "reg_alpha": 0.14640106561491475,
    "gamma": 0.9528447400482888,
    "max_bin": 512,
    "tree_method": "hist",
    "enable_categorical": True,
}


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    import os

    import xgboost as xgb

    device = "cuda" if os.environ.get("S6E11_ON_KAGGLE") else "cpu"
    model = xgb.XGBClassifier(**CONFIG, device=device, random_state=seed)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
