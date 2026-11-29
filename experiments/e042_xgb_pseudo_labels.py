"""e042 - e017 + pseudo-labelled test rows.

Parent: e017 (CV 0.95022). One change: in each fold, after fitting e017's model, label the test rows
it is confident about (score > 0.8 -> fraud; bottom 50% of test scores -> non-fraud), add them to
the training rows and refit. Predict valid/test with the second model.
Why: more rows in the regions the model already understands; the extra confident frauds could sharpen
the fraud/non-fraud boundary. Test labels are never used, only the fold model's own predictions;
target encodings still come from real training labels only.

Run: uv run python -m experiments.e042_xgb_pseudo_labels
"""

import numpy as np
import pandas as pd

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e042_xgb_pseudo_labels"
DESCRIPTION = "e017 refit with confident test rows pseudo-labelled (p>0.8 -> 1, bottom 50% -> 0)"
P_POS, Q_NEG = 0.8, 0.5
CONFIG = {**XGB_PARAMS, "pseudo_pos_threshold": P_POS, "pseudo_neg_quantile": Q_NEG}


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        first = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed).fit(X_tr, y_tr)
        p = first.predict_proba(X_test)[:, 1]
        pos, neg = p > P_POS, p < np.quantile(p, Q_NEG)
        print(f"  pseudo-labels: {pos.sum()} fraud, {neg.sum()} non-fraud", flush=True)
        X_aug = pd.concat([X_tr, X_test[pos], X_test[neg]], ignore_index=True)
        y_aug = np.concatenate([y_tr.to_numpy(), np.ones(pos.sum()), np.zeros(neg.sum())])
        model = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed).fit(X_aug, y_aug)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits, CONFIG)
