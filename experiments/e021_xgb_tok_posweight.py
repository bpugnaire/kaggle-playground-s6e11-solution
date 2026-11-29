"""e021 - e017 with a higher weight on fraud rows (scale_pos_weight = 5).

Parent: e017. One change: XGBoost scale_pos_weight 1 -> 5 (each fraud row counts like 5 normal rows;
the full "balanced" value would be ~58).
Why: fraud is 1.7% of rows. Upweighting the rare class makes the trees spend more splits on separating
fraud cases. For AUC (a ranking metric) this usually does little, and the writeups we read report no
gain (research/fe_summary.md), but it changes which splits are chosen, so it may help or add diversity.
We use 5 rather than 58: large weights make the model overconfident on few rows.

Run: uv run python -m experiments.e021_xgb_tok_posweight
"""

from common.cv import run_cv
from common.models import make_xgb_te_fit_predict
from experiments.e004_xgb_tuned import CONFIG as PARENT_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e021_xgb_tok_posweight"
DESCRIPTION = "e017 with scale_pos_weight=5"
XGB_PARAMS = {**PARENT_PARAMS, "scale_pos_weight": 5}

if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    config = {**XGB_PARAMS, "te_cols": TE_COLS, "helper_te_cols": helper}
    run_cv(EXP_ID, DESCRIPTION, make_xgb_te_fit_predict(XGB_PARAMS, TE_COLS + helper, helper), X, y, X_test, splits, config)
