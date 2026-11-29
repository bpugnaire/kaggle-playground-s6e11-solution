"""e036 - LightGBM on e017's engineered features, with settings mirroring the tuned XGBoost (e004).

Parent: e001 (LightGBM, raw features, untuned: 63 leaves, CV 0.94548). Changes: e017's features and
shallow trees like the tuned XGBoost: max_depth 3 / 8 leaves, the same regularisation (min child hessian,
L1/L2, min split gain = XGBoost gamma), row/column subsampling and 1100 trees at learning rate 0.05.
No LightGBM tuning was ever run; mirroring the tuned XGBoost is a reasonable "good config".
Why: every family that got these features reached ~0.95; LightGBM (leaf-wise growth, its own categorical
splits for the text columns) adds a third tree family.

TE fitted inside each training fold. Runs on the Mac CPU.

Run: uv run python -m experiments.e036_lgbm_tok_features
"""

from common.cv import run_cv
from common.models import make_gbdt_te_fit_predict
from experiments.e004_xgb_tuned import CONFIG as XGB
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e036_lgbm_tok_features"
DESCRIPTION = "LightGBM on e017 features, settings mirroring tuned XGBoost (depth 3, 1100 trees)"
LGB_PARAMS = {
    "n_estimators": XGB["n_estimators"],
    "learning_rate": XGB["learning_rate"],
    "max_depth": XGB["max_depth"],
    "num_leaves": 2 ** XGB["max_depth"],
    "min_sum_hessian_in_leaf": XGB["min_child_weight"],
    "subsample": XGB["subsample"],
    "subsample_freq": 1,
    "colsample_bytree": XGB["colsample_bytree"],
    "reg_lambda": XGB["reg_lambda"],
    "reg_alpha": XGB["reg_alpha"],
    "min_split_gain": XGB["gamma"],
    "max_bin": 511,
    "verbose": -1,
}


def make_model(X_tr, seed):
    import lightgbm as lgb

    return lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed)


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_gbdt_te_fit_predict(make_model, TE_COLS + helper, helper), X, y, X_test, splits,
           {**LGB_PARAMS, "features": "e017", "helper_te_cols": helper})
