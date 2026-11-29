"""e001 - LightGBM baseline on raw features.

Hypothesis: a plain GBDT on the raw columns gives us a reference CV score.
Every later idea is compared against this number.

Run:  uv run python -m experiments.e001_lgbm_baseline

To try a new idea, COPY this file to a new number (e002_...), change one thing,
and write the hypothesis in the docstring. Don't edit an experiment that has already run:
its results.md row and artifacts must keep matching its code.
"""

import lightgbm as lgb

from common.cv import run_cv
from common.data import basic_features, load_data

EXP_ID = "e001_lgbm_baseline"
DESCRIPTION = "LightGBM, raw features, fixed 1000 trees"

CONFIG = {
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 1.0,
    "verbose": -1,
}


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    # Fixed number of trees, no early stopping on X_va: early stopping on the
    # fold we score would make the CV slightly optimistic.
    model = lgb.LGBMClassifier(**CONFIG, random_state=seed)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
