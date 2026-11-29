"""e048 - CatBoost on e017 features with the best SHALLOW settings from t003 (tuned on a Kaggle T4 GPU).

Parent: e035 (CatBoost CPU, e005 settings: depth 4, CV 0.95025). Change: t003 cat_shallow's settings
(Optuna, 241 trials, inner AUC 0.95363 on an 80/20 split of fold 0's TRAINING rows; depth 3, 1197 trees at
lr 0.08). Final run: lr 0.032 with 2.5x the trees (2993). Runs on the GPU like the tuning; note CatBoost's GPU
version differs slightly from the CPU one (e035), so this compares settings AND device.
Fold 0 is the clean check for tuning optimism (folds 1-4 contain the tuning rows). TE fitted inside each fold.

Run on Kaggle (2 T4s, folds split between them): uv run python -m common.kaggle_kernel push experiments/e048_catboost_tuned_shallow_gpu.py
"""

import os

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.models import make_gbdt_te_fit_predict

KAGGLE_PIP = ["catboost==1.2.10"]
KAGGLE_GPU = "NvidiaTeslaT4"

EXP_ID = "e048_catboost_tuned_shallow_gpu"
DESCRIPTION = "CatBoost shallow (t003 best, depth 3), lr 0.032, 2993 trees, GPU, e017 features"
PARAMS = {"depth": 3, "l2_leaf_reg": 0.5212883556758557, "random_strength": 0.519476746478504,
          "bagging_temperature": 0.000738496139262565, "border_count": 254, "iterations": 2993, "learning_rate": 0.032}


def make_model(X_tr, seed):
    from catboost import CatBoostClassifier

    cats = [c for c in X_tr.columns if str(X_tr[c].dtype) == "category"]
    gpu = bool(os.environ.get("S6E11_ON_KAGGLE"))
    return CatBoostClassifier(**PARAMS, task_type="GPU" if gpu else "CPU", thread_count=-1, random_seed=seed,
                              verbose=False, cat_features=cats)


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_gbdt_te_fit_predict(make_model, TE_COLS + helper, helper), X, y, X_test, splits,
           {**PARAMS, "features": "e017", "helper_te_cols": helper, "tuning": "t003 cat_shallow (GPU)"})
