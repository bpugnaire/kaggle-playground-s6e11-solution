"""e013 - e012 (XGBoost + TE 5 cols + number-part TE) with the settings re-tuned by t002.

Parent: e012. One change: XGBoost settings from artifacts/t002_tune_xgb_te5/xgb_best_params.json
(tuned on raw + TE of 5 cols, i.e. e007's features; e012's part encodings didn't exist yet).
t002: depth 2 beats depth 3 once target encodings are in (inner AUC 0.95246 vs 0.95167 for
e004's settings). Fixed tree count = best_iteration (1003) x ~1.2, no early stopping on scored folds.

Run: uv run python -m experiments.e013_xgb_parts_retuned
"""

import os

import pandas as pd

from common.cv import run_cv
from common.data import basic_features, load_data
from common.features import add_target_encoding, number_parts
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e012_xgb_te5_parts import PART_COLS, PART_SOURCE_COLS

KAGGLE_PIP = ["xgboost==3.4.1"]

EXP_ID = "e013_xgb_parts_retuned"
DESCRIPTION = "e012 features + t002 settings (depth 2), fixed 1200 trees"
XGB_PARAMS = {
    "n_estimators": 1200,
    "learning_rate": 0.05,
    "max_depth": 2,
    "min_child_weight": 9.477579832500245,
    "subsample": 0.5570453487522549,
    "colsample_bytree": 0.8603573860866495,
    "reg_lambda": 1.9442095561092316,
    "reg_alpha": 1.2860576439622682,
    "gamma": 3.5044142401659024,
    "max_bin": 512,
    "tree_method": "hist",
    "enable_categorical": True,
}
CONFIG = {**XGB_PARAMS, "te_cols": TE_COLS, "part_te_cols": PART_COLS}


def make_fit_predict(xgb_params):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + PART_COLS, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=PART_COLS) for d in (X_tr, X_va, X_test))
        device = "cuda" if os.environ.get("S6E11_ON_KAGGLE") else "cpu"
        model = xgb.XGBClassifier(**xgb_params, device=device, random_state=seed)
        model.fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]
    return fit_predict


def load_features():
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    p_tr, p_te = number_parts(PART_SOURCE_COLS)
    return pd.concat([X, p_tr], axis=1), y, pd.concat([X_test, p_te], axis=1), splits


if __name__ == "__main__":
    X, y, X_test, splits = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(XGB_PARAMS), X, y, X_test, splits, CONFIG)
