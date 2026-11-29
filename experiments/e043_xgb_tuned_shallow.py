"""e043_xgb_tuned_shallow - XGBoost on e017 features with the best SHALLOW settings from t003.

Parent: e017_xgb_parts_gpt2tok (CV 0.95022, e004 settings: depth 3, 1100 trees at lr 0.05). One change: the hyperparameters found by t003 xgb_shallow (Optuna, 105 trials,
inner AUC 0.95384 on an 80/20 split of fold 0's TRAINING rows; best trees 1355 at lr 0.05).
Final run: lr 0.02 with 2.5x the trees (3388), as e014 did. Fold 0's validation rows were never used in tuning,
so fold 0 is the clean check for tuning optimism (folds 1-4 contain the tuning rows).
TE fitted inside each training fold.

Run: uv run python -m experiments.e043_xgb_tuned_shallow
"""

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.models import make_xgb_te_fit_predict

EXP_ID = "e043_xgb_tuned_shallow"
DESCRIPTION = "XGBoost shallow (t003 best, depth 2), lr 0.02, 3388 trees, e017 features"
PARAMS = {
    "max_depth": 2,
    "min_child_weight": 0.6467334164987755,
    "subsample": 0.6069165207541306,
    "colsample_bytree": 0.2789675210688663,
    "reg_lambda": 0.295760190901756,
    "reg_alpha": 2.2070774670893907,
    "gamma": 0.24617534515740983,
    "max_bin": 256,
    "n_estimators": 3388,
    "learning_rate": 0.02,
    "tree_method": "hist",
    "enable_categorical": True,
    "n_jobs": 5
}

if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_xgb_te_fit_predict(PARAMS, TE_COLS + helper, helper), X, y, X_test, splits,
           {**PARAMS, "features": "e017", "helper_te_cols": helper, "tuning": "t003 xgb_shallow"})
