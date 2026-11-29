"""e011 - e007 (XGBoost + TE 5 cols) + count encoding.

Parent: e007. One change: add cnt_<col> = how often each exact value appears in train + test +
the original dataset, for the 6 continuous columns (same as the FE screen's "count" variant:
+0.0003, 4/5 folds on LightGBM).
Hypothesis: the generator reuses values from the original; how often a value is reused may say
something the fraud rate per value (TE) doesn't.

Uses test and original FEATURES without labels (allowed, see CLAUDE.md).

Run: uv run python -m experiments.e011_xgb_te5_count
"""

import pandas as pd

from common.cv import run_cv
from common.data import ROOT, basic_features, load_data
from common.features import count_encoding
from experiments.e007_xgb_te5 import CONFIG, fit_predict  # noqa: F401  (same model and TE as e007)

EXP_ID = "e011_xgb_te5_count"
DESCRIPTION = "e007 + count encoding of 6 continuous cols (train+test+original)"
COUNT_COLS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
              "velocity_score", "merchant_risk_score"]

if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    orig = pd.read_csv(ROOT / "data/original/credit_card_fraud_2026.csv")
    X, X_test = count_encoding(X, X_test, COUNT_COLS, extra=orig)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, {**CONFIG, "count_cols": COUNT_COLS})
