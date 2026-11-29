"""e070 - pure XGBoost (no GLM start) with e043's tuned shallow settings, on e063's feature set.

Parent: e043 (XGBoost depth 2, t003-tuned, e017 features, CV 0.95072). One change: the inputs = e063's (the
LightGBM that scores 0.95109): + digit keys (int(x/10), int(10x), leading digits), + the row count behind every
encoded key, + token encodings pooled across columns. Settings unchanged (depth 2, lr 0.02, 3388 trees, colsample
0.28, subsample 0.61, ...).
Why: on e017's features XGBoost was our best tree model (0.95072 vs LightGBM e036 0.95033, CatBoost e035 0.95025).
LightGBM only pulled ahead because it alone got the new features; this gives XGBoost the same ones.
Counts and digit keys are label-free (train + test); encodings inside each fold (inner folds for training rows).

Run: uv run python -m experiments.e070_xgb_pooled_features
"""

from common.cv import run_cv
from common.models import make_pooled_tree_fit_predict
from experiments.e043_xgb_tuned_shallow import PARAMS as E043
from experiments.e063_lgbm_pooled_tokens import load_features

EXP_ID = "e070_xgb_pooled_features"
DESCRIPTION = "pure XGBoost, e043 tuned shallow settings (depth 2, 3388 trees), on e063's inputs (counts, digits, pooled)"
PARAMS = {**E043, "n_jobs": 8}


def make_model(X_tr, seed):
    import xgboost as xgb
    return xgb.XGBClassifier(**PARAMS, random_state=seed)


if __name__ == "__main__":
    X, y, X_test, splits, keys, helper, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_pooled_tree_fit_predict(make_model, keys, helper, groups), X, y, X_test, splits,
           {**PARAMS, "features": "e063 inputs", "te_keys": keys, "pooled_groups": groups})
