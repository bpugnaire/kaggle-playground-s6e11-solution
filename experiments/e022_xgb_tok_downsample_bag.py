"""e022 - e017 trained on negative-downsampled bags.

Parent: e017. One change: instead of one XGBoost on all training rows, train 4 XGBoosts, each on ALL
fraud rows + a different random 25% of the normal rows, and average their logits.
Why: with 1.7% fraud, most rows are "easy" normal rows. Each bag sees a 4x more balanced mix, and the
4 bags together still see every normal row once. Averaging bags also reduces variance. Downsampling
only shifts probabilities by a constant in logit space, which AUC ignores. The TE is computed on all
training rows first (same features as e017), only the XGBoost fit uses the bags.

Run: uv run python -m experiments.e022_xgb_tok_downsample_bag
"""

import os

import numpy as np

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e022_xgb_tok_downsample_bag"
DESCRIPTION = "e017 with 4 bags of all frauds + 25% of non-frauds, logits averaged"
N_BAGS = 4


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        y_arr = y_tr.to_numpy()
        pos, neg = np.flatnonzero(y_arr == 1), np.flatnonzero(y_arr == 0)
        neg_split = np.array_split(np.random.default_rng(seed).permutation(neg), N_BAGS)
        device = "cuda" if os.environ.get("S6E11_ON_KAGGLE") else "cpu"
        z_va, z_te = np.zeros(len(X_va)), np.zeros(len(X_test))
        for b, neg_b in enumerate(neg_split):
            idx = np.sort(np.concatenate([pos, neg_b]))
            model = xgb.XGBClassifier(**XGB_PARAMS, device=device, random_state=seed + b)
            model.fit(X_tr.iloc[idx], y_arr[idx])
            z_va += model.predict(X_va, output_margin=True) / N_BAGS
            z_te += model.predict(X_test, output_margin=True) / N_BAGS
        return 1 / (1 + np.exp(-z_va)), 1 / (1 + np.exp(-z_te))
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    config = {**XGB_PARAMS, "te_cols": TE_COLS, "helper_te_cols": helper, "n_bags": N_BAGS, "neg_fraction_per_bag": 1 / N_BAGS}
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits, config)
