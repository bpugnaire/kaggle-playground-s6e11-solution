"""e045_lgbm_tuned_shallow - LightGBM on e017 features with the best SHALLOW settings from t003.

Parent: e036_lgbm_tok_features (CV 0.95033, settings copied from XGBoost). One change: the hyperparameters found by t003 lgbm_shallow (Optuna, 219 trials,
inner AUC 0.95397 on an 80/20 split of fold 0's TRAINING rows; best trees 755 at lr 0.05).
Final run: lr 0.02 with 2.5x the trees (1888), as e014 did. Fold 0's validation rows were never used in tuning,
so fold 0 is the clean check for tuning optimism (folds 1-4 contain the tuning rows).
TE fitted inside each training fold.

Run: uv run python -m experiments.e045_lgbm_tuned_shallow
"""

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.models import make_gbdt_te_fit_predict

EXP_ID = "e045_lgbm_tuned_shallow"
DESCRIPTION = "LightGBM shallow (t003 best, depth 3, 8 leaves), lr 0.02, 1888 trees, e017 features"
PARAMS = {
    "max_depth": 3,
    "min_child_samples": 958,
    "min_sum_hessian_in_leaf": 0.0019516778486278268,
    "subsample": 0.5651385297553753,
    "colsample_bytree": 0.3133545037251594,
    "reg_lambda": 0.09932761454525395,
    "reg_alpha": 1.6812491269790069,
    "min_split_gain": 1.055904659324694,
    "cat_smooth": 2.8698536171068683,
    "max_bin": 255,
    "n_estimators": 1888,
    "learning_rate": 0.02,
    "subsample_freq": 1,
    "n_jobs": 5,
    "verbose": -1,
    "num_leaves": 8
}


def make_model(X_tr, seed):
    import lightgbm as lgb

    return lgb.LGBMClassifier(**PARAMS, random_state=seed)


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_gbdt_te_fit_predict(make_model, TE_COLS + helper, helper), X, y, X_test, splits,
           {**PARAMS, "features": "e017", "helper_te_cols": helper, "tuning": "t003 lgbm_shallow"})
