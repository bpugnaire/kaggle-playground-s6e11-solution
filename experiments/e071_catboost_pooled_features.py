"""e071 - pure CatBoost with e048's tuned shallow settings, on e063's feature set, on CPU.

Parent: e048 (CatBoost depth 3, t003-tuned, e017 features, Kaggle GPU, CV 0.95041). One change: the inputs = e063's
(+ digit keys, + row counts of every encoded key, + token encodings pooled across columns). Settings unchanged
(depth 3, lr 0.032, 2993 trees, l2 0.52, ...). It runs on the Mac's CPU (CatBoost's CPU and GPU versions differ
slightly: e035 CPU vs e048 GPU), so the comparison mixes features and device; e035 (CPU, e017 features, depth 4)
is the CPU reference.
Why: same as e070: give every tree family the features that lifted LightGBM from 0.95033 to 0.95109.
Raw categorical columns stay CatBoost categoricals (its own ordered target statistics for them).

Run: uv run python -m experiments.e071_catboost_pooled_features
"""

from common.cv import run_cv
from common.models import make_pooled_tree_fit_predict
from experiments.e048_catboost_tuned_shallow_gpu import PARAMS as E048
from experiments.e063_lgbm_pooled_tokens import load_features

EXP_ID = "e071_catboost_pooled_features"
DESCRIPTION = "pure CatBoost, e048 tuned shallow settings (depth 3, 2993 trees), CPU, on e063's inputs"
PARAMS = dict(E048)


def make_model(X_tr, seed):
    from catboost import CatBoostClassifier
    cats = [c for c in X_tr.columns if str(X_tr[c].dtype) == "category"]
    return CatBoostClassifier(**PARAMS, task_type="CPU", thread_count=-1, random_seed=seed, verbose=False,
                              cat_features=cats)


if __name__ == "__main__":
    X, y, X_test, splits, keys, helper, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_pooled_tree_fit_predict(make_model, keys, helper, groups), X, y, X_test, splits,
           {**PARAMS, "features": "e063 inputs", "device": "CPU", "te_keys": keys, "pooled_groups": groups})
