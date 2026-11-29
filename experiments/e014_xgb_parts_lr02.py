"""e014 - e013 with a lower learning rate (0.05 -> 0.02) and 2.5x the trees (1200 -> 3000).

Parent: e013. One change: learning rate (and tree count scaled with it, so the total
"amount of learning" is the same).
Hypothesis: smaller steps average over more trees, which is usually a small but reliable
gain (+0.0002 to +0.0005), paid for with 2.5x the training time. Done last on purpose: it
would slow down every experiment before it.

Run: uv run python -m experiments.e014_xgb_parts_lr02
"""

from common.cv import run_cv
from experiments.e013_xgb_parts_retuned import CONFIG as PARENT_CONFIG
from experiments.e013_xgb_parts_retuned import XGB_PARAMS, load_features, make_fit_predict

EXP_ID = "e014_xgb_parts_lr02"
DESCRIPTION = "e013 with learning rate 0.02, 3000 trees"
PARAMS = {**XGB_PARAMS, "learning_rate": 0.02, "n_estimators": 3000}
CONFIG = {**PARENT_CONFIG, "learning_rate": 0.02, "n_estimators": 3000}

if __name__ == "__main__":
    X, y, X_test, splits = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(PARAMS), X, y, X_test, splits, CONFIG)
