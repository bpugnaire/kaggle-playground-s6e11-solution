"""e023 - control for e022: 4 XGBoosts with different seeds, each on ALL training rows, logits averaged.

Parent: e017. One change: average 4 seed-bagged models (no downsampling).
Why: e022 (4 downsampled bags) beat e017 by +0.00035 on 5/5 folds. That gain could come from the
downsampling or just from averaging 4 models. This run has the averaging without the downsampling:
if it matches e022, the downsampling itself does nothing. (4x the compute of e017, ~4x of one e022 bag.)

Run: uv run python -m experiments.e023_xgb_tok_seedbag
"""

import os

import numpy as np

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e023_xgb_tok_seedbag"
DESCRIPTION = "control: e017 with 4 seed bags on all rows, logits averaged"
N_BAGS = 4


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        device = "cuda" if os.environ.get("S6E11_ON_KAGGLE") else "cpu"
        z_va, z_te = np.zeros(len(X_va)), np.zeros(len(X_test))
        for b in range(N_BAGS):
            model = xgb.XGBClassifier(**XGB_PARAMS, device=device, random_state=seed + b)
            model.fit(X_tr, y_tr)
            z_va += model.predict(X_va, output_margin=True) / N_BAGS
            z_te += model.predict(X_test, output_margin=True) / N_BAGS
        return 1 / (1 + np.exp(-z_va)), 1 / (1 + np.exp(-z_te))
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    config = {**XGB_PARAMS, "te_cols": TE_COLS, "helper_te_cols": helper, "n_bags": N_BAGS, "downsampling": None}
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits, config)
