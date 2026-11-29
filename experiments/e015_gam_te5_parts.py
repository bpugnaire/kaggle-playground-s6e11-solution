"""e015 - e010 (GAM + TE 5 cols) + target encoding of the number parts (as in e012).

Parent: e010. One change: add the 8 integer/decimal-part target encodings that gave XGBoost
+0.0013 (e012 vs e007). The raw parts themselves are not given to the model.
Hypothesis: target encoding helped the GAM even more than XGBoost (+0.0033 vs +0.0012), since
smooth splines can't follow value-level jumps; the parts should help it at least as much.

Run: uv run python -m experiments.e015_gam_te5_parts
"""

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e008_gam_splines import build_model
from experiments.e010_gam_te5 import CONFIG as PARENT_CONFIG
from experiments.e012_xgb_te5_parts import PART_COLS
from experiments.e013_xgb_parts_retuned import load_features

EXP_ID = "e015_gam_te5_parts"
DESCRIPTION = "e010 GAM + TE of integer and decimal parts of 4 numeric cols"
CONFIG = {**PARENT_CONFIG, "part_te_cols": PART_COLS}


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + PART_COLS, smoothing=20)
    X_tr, X_va, X_test = (d.drop(columns=PART_COLS) for d in (X_tr, X_va, X_test))
    model = build_model(X_tr).fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    X, y, X_test, splits = load_features()
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
