"""e005 - CatBoost with settings tuned by t001, raw features.

Parent: e001 (same features, different GBDT library + tuned settings).
Hypothesis: CatBoost handles the text/category columns with its own ordered target
statistics and grows symmetric trees, so it should differ from LightGBM/XGBoost and add
to the ensemble even if its CV is similar (t001 inner AUC 0.95053).

Settings come from artifacts/t001_tune_gbdt/catboost_best_params.json (tuned on fold 0's
training rows only). No early stopping on the scored fold: a fixed iteration count =
best_iteration (2213) x ~1.2, because each fold model trains on all 4 training folds.

Run on Kaggle: uv run python -m common.kaggle_kernel push experiments/e005_catboost_tuned.py
"""

from common.cv import run_cv
from common.data import basic_features, load_data

KAGGLE_PIP = ["catboost==1.2.10"]
KAGGLE_GPU = "NvidiaTeslaT4"

EXP_ID = "e005_catboost_tuned"
DESCRIPTION = "CatBoost tuned (t001), raw features, fixed 2650 iterations"
CONFIG = {
    "iterations": 2650,
    "learning_rate": 0.05,
    "depth": 4,
    "l2_leaf_reg": 1.705196038356554,
    "random_strength": 0.4969635289385145,
    "bagging_temperature": 0.015457273703162546,
    "border_count": 128,
    "min_data_in_leaf": 2,
}


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    import os

    from catboost import CatBoostClassifier

    cat_cols = [c for c in X_tr.columns if str(X_tr[c].dtype) == "category"]
    task = "GPU" if os.environ.get("S6E11_ON_KAGGLE") else "CPU"
    model = CatBoostClassifier(**CONFIG, task_type=task, random_seed=seed, verbose=False, cat_features=cat_cols)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
