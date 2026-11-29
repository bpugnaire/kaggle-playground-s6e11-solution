"""e044_xgb_tuned_deep - XGBoost on e017 features with the best DEEP settings from t003.

Parent: e017_xgb_parts_gpt2tok (CV 0.95022, e004 settings: depth 3, 1100 trees at lr 0.05). One change: the hyperparameters found by t003 xgb_deep (Optuna, 159 trials,
inner AUC 0.95399 on an 80/20 split of fold 0's TRAINING rows; best trees 1019 at lr 0.05).
Final run: lr 0.02 with 2.5x the trees (2548), as e014 did. Fold 0's validation rows were never used in tuning,
so fold 0 is the clean check for tuning optimism (folds 1-4 contain the tuning rows).
TE fitted inside each training fold.

Run: uv run python -m experiments.e044_xgb_tuned_deep
"""

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.models import make_xgb_te_fit_predict

EXP_ID = "e044_xgb_tuned_deep"
DESCRIPTION = "XGBoost deep (t003 best, depth 5), lr 0.02, 2548 trees, e017 features"
PARAMS = {
    "max_depth": 5,
    "min_child_weight": 1.038062093844473,
    "subsample": 0.6767790653346327,
    "colsample_bytree": 0.2635357179655164,
    "reg_lambda": 7.111308165486743,
    "reg_alpha": 0.002894626182823172,
    "gamma": 4.43346743175161,
    "max_bin": 256,
    "n_estimators": 2548,
    "learning_rate": 0.02,
    "tree_method": "hist",
    "enable_categorical": True,
    "n_jobs": 5
}

if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_xgb_te_fit_predict(PARAMS, TE_COLS + helper, helper), X, y, X_test, splits,
           {**PARAMS, "features": "e017", "helper_te_cols": helper, "tuning": "t003 xgb_deep"})
