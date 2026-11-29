"""e047 - e043 (tuned shallow XGBoost) trained on negative-downsampled bags, as e022.

Parent: e043 (CV 0.95072). One change: 4 XGBoosts, each on ALL fraud rows + a different 25% of the
non-fraud rows, logits averaged (e022's recipe, which gave +0.00035 on 5/5 on top of e017).
Same tuned settings (depth 2, colsample 0.28...), lr 0.02, 3388 trees per bag. TE computed on all
training rows first; only the XGBoost fits use the bags.

Run: uv run python -m experiments.e047_xgb_tuned_shallow_bag
"""

import numpy as np

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.features import add_target_encoding
from experiments.e043_xgb_tuned_shallow import PARAMS

EXP_ID = "e047_xgb_tuned_shallow_bag"
DESCRIPTION = "e043 with 4 bags of all frauds + 25% of non-frauds, logits averaged"
N_BAGS = 4


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        y_arr = y_tr.to_numpy()
        pos, neg = np.flatnonzero(y_arr == 1), np.flatnonzero(y_arr == 0)
        neg_split = np.array_split(np.random.default_rng(seed).permutation(neg), N_BAGS)
        z_va, z_te = np.zeros(len(X_va)), np.zeros(len(X_test))
        for b, neg_b in enumerate(neg_split):
            idx = np.sort(np.concatenate([pos, neg_b]))
            model = xgb.XGBClassifier(**{**PARAMS, "n_jobs": 8}, random_state=seed + b)
            model.fit(X_tr.iloc[idx], y_arr[idx])
            z_va += model.predict(X_va, output_margin=True) / N_BAGS
            z_te += model.predict(X_test, output_margin=True) / N_BAGS
        return 1 / (1 + np.exp(-z_va)), 1 / (1 + np.exp(-z_te))
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits,
           {**PARAMS, "n_jobs": 8, "features": "e017", "helper_te_cols": helper, "n_bags": N_BAGS, "neg_fraction_per_bag": 1 / N_BAGS})
