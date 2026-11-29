"""e038 - "vertical stacking": a specialist XGBoost that corrects s003's scores in the quiet zone.

Parent: s003_stack (CV 0.95114). One change: a second-level model for the rows s003 scores BELOW its
95th percentile ("quiet" rows: not very suspicious, not obviously honest). eda/08: frauds in the
50-90% score band cause 62% of the lost AUC, and inside each band s003 separates frauds from
non-frauds poorly (within-band AUC 0.57-0.62).
How: the specialist starts from s003's logit (base_margin) and only learns a CORRECTION, trained on
quiet training rows only, with e017's features (raw + TE of values, parts, GPT-2 tokens). Rows above
the threshold keep s003's score. In the full data the loud-flag frauds dominate the loss; here the
model only sees the quiet rows, so whatever separates quiet frauds from quiet non-frauds gets its
attention.
No leakage: s003's score for each training row is its OUT-OF-FOLD prediction (standard stacking, same
shared folds); the threshold is the 95% quantile of the training-fold scores; test rows use s003's
test predictions. TE fitted inside each training fold.

Run: uv run python -m experiments.e038_cascade_quiet_zone
"""

import numpy as np

from common.cv import ARTIFACTS, run_cv
from common.features import add_target_encoding
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e038_cascade_quiet_zone"
DESCRIPTION = "s003 + XGBoost correction (base_margin = s003 logit) trained on rows below s003's 95th pct"
BASE = "s003_stack"
BAND_TOP = 0.95
PARAMS = {**XGB_PARAMS, "n_estimators": 400, "learning_rate": 0.02}
CONFIG = {**PARAMS, "base": BASE, "band_top_quantile": BAND_TOP}


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def make_fit_predict(helper, base_oof, base_test):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        z_tr, z_va, z_te = logit(base_oof[X_tr.index]), logit(base_oof[X_va.index]), logit(base_test)
        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        thr = np.quantile(z_tr, BAND_TOP)
        m = z_tr < thr
        model = xgb.XGBClassifier(**PARAMS, random_state=seed)
        model.fit(X_tr[m], y_tr[m], base_margin=z_tr[m])
        out = []
        for X_, z in ((X_va, z_va), (X_test, z_te)):
            z = z.copy()
            q = z < thr
            z[q] = model.predict(X_[q], base_margin=z[q], output_margin=True)
            out.append(1 / (1 + np.exp(-z)))
        return out[0], out[1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    base_oof = np.load(ARTIFACTS / BASE / "oof_preds.npy")
    base_test = np.load(ARTIFACTS / BASE / "test_preds.npy")
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper, base_oof, base_test), X, y, X_test, splits, CONFIG)
