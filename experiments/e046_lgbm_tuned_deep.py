"""e046_lgbm_tuned_deep - LightGBM on e017 features with the best DEEP settings from t003.

Parent: e036_lgbm_tok_features (CV 0.95033, settings copied from XGBoost). One change: the hyperparameters found by t003 lgbm_deep (Optuna, 293 trials,
inner AUC 0.95375 on an 80/20 split of fold 0's TRAINING rows; best trees 427 at lr 0.05).
Final run: lr 0.02 with 2.5x the trees (1068), as e014 did. Fold 0's validation rows were never used in tuning,
so fold 0 is the clean check for tuning optimism (folds 1-4 contain the tuning rows).
TE fitted inside each training fold.

Run: uv run python -m experiments.e046_lgbm_tuned_deep
"""

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.models import make_gbdt_te_fit_predict

EXP_ID = "e046_lgbm_tuned_deep"
DESCRIPTION = "LightGBM deep (t003 best, depth 5, 23 leaves), lr 0.02, 1068 trees, e017 features"
PARAMS = {
    "max_depth": 5,
    "num_leaves": 23,
    "min_child_samples": 911,
    "min_sum_hessian_in_leaf": 29.37722209197727,
    "subsample": 0.967281301305852,
    "colsample_bytree": 0.24007819207890282,
    "reg_lambda": 0.018072900057426393,
    "reg_alpha": 0.006267988950913053,
    "min_split_gain": 1.3745295108892746,
    "cat_smooth": 26.952202200788772,
    "max_bin": 255,
    "n_estimators": 1068,
    "learning_rate": 0.02,
    "subsample_freq": 1,
    "n_jobs": 5,
    "verbose": -1
}


def make_model(X_tr, seed):
    import lightgbm as lgb

    return lgb.LGBMClassifier(**PARAMS, random_state=seed)


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_gbdt_te_fit_predict(make_model, TE_COLS + helper, helper), X, y, X_test, splits,
           {**PARAMS, "features": "e017", "helper_te_cols": helper, "tuning": "t003 lgbm_deep"})
