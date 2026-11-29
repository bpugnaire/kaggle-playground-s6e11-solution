"""e039 - e017 trained with a ranking objective (rank:pairwise) instead of log-loss.

Parent: e017 (CV 0.95022). One change: objective. AUC = share of (fraud, non-fraud) pairs in the right
order. rank:pairwise trains on exactly such pairs (each row is paired with random rows of the other
label, lambdarank_pair_method="mean"), so every fraud counts the same, quiet or loud. Log-loss instead
keeps pushing confident rows further (the loud frauds dominate). Same trees/settings as e017; one
query group = all training rows. Scores are turned into 0-1 with a sigmoid (AUC only uses the order).

Run: uv run python -m experiments.e039_xgb_rank_pairwise
"""

import numpy as np

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e039_xgb_rank_pairwise"
DESCRIPTION = "e017 with objective rank:pairwise (pairs fraud vs non-fraud, 8 per row)"
PAIRS = 8
CONFIG = {**XGB_PARAMS, "objective": "rank:pairwise", "lambdarank_pair_method": "mean",
          "lambdarank_num_pair_per_sample": PAIRS}


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        model = xgb.XGBRanker(**XGB_PARAMS, objective="rank:pairwise", lambdarank_pair_method="mean",
                              lambdarank_num_pair_per_sample=PAIRS, random_state=seed)
        model.fit(X_tr, y_tr, qid=np.zeros(len(X_tr), dtype=int))
        sig = lambda s: 1 / (1 + np.exp(-s))
        return sig(model.predict(X_va)), sig(model.predict(X_test))
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits, CONFIG)
