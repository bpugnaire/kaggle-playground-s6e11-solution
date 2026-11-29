"""e072 - e070 (pure XGBoost on e063's features) bagged over 5 seeds.

Parent: e070 (CV 0.95104). One change: 5 copies of e070, each with its own seed for the target encodings' inner
folds (normal and pooled) and XGBoost's row/column sampling; their log-odds are averaged.
Why: the same bag lifted LightGBM e063 -> e067 by +0.00027 (5/5).

Run: uv run python -m experiments.e072_xgb_pooled_bag5
"""

from common.cv import run_cv
from common.models import make_pooled_tree_fit_predict
from experiments.e063_lgbm_pooled_tokens import load_features
from experiments.e070_xgb_pooled_features import PARAMS, make_model

EXP_ID = "e072_xgb_pooled_bag5"
DESCRIPTION = "e070 pure XGBoost bagged over 5 seeds (TE inner folds, pooled TE, XGBoost sampling), log-odds averaged"
N_SEEDS = 5

if __name__ == "__main__":
    X, y, X_test, splits, keys, helper, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_pooled_tree_fit_predict(make_model, keys, helper, groups, n_seeds=N_SEEDS),
           X, y, X_test, splits,
           {**PARAMS, "features": "e063 inputs", "te_keys": keys, "pooled_groups": groups, "n_seeds": N_SEEDS})
