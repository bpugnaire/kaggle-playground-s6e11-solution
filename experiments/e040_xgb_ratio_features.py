"""e040 - e017 + "relative anomaly" features from the fraud domain (ratios, value vs its group).

Parent: e017 (CV 0.95022). One change: 8 new columns, all computed WITHOUT labels on train + test
features together:
- amount / balance, velocity / (txn count + 1), hours since last txn x txn count,
  balance / (card age + 1), amount / customer age;
- amount vs its merchant category: log(amount) minus the category's median log(amount), and the
  amount's percentile inside its category; distance's percentile inside its channel.
Why: an additive model can't build a ratio, and depth-3 trees only approximate one. Quiet frauds might
be "a normal amount, but large for THIS balance / category". Uses test features (no labels).

Run: uv run python -m experiments.e040_xgb_ratio_features
"""

import numpy as np
import pandas as pd

from common.cv import run_cv
from common.models import make_xgb_te_fit_predict
from experiments.e004_xgb_tuned import CONFIG as XGB_PARAMS
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

EXP_ID = "e040_xgb_ratio_features"
DESCRIPTION = "e017 + 8 ratio / value-vs-group features (label-free, train+test)"


def ratio_features(X, X_test):
    a = pd.concat([X, X_test], ignore_index=True)
    f = pd.DataFrame(index=a.index)
    f["r_amount_balance"] = a.amount_usd / (a.account_balance_usd + 1)
    f["r_velocity_per_txn"] = a.velocity_score / (a.txn_count_last_24h + 1)
    f["r_hours_x_txn"] = a.hours_since_last_txn * a.txn_count_last_24h
    f["r_balance_per_card_age"] = a.account_balance_usd / (a.card_age_months + 1)
    f["r_amount_per_age"] = a.amount_usd / a.customer_age
    la = np.log1p(a.amount_usd)
    f["r_amount_vs_cat"] = la - la.groupby(a.merchant_category, observed=True).transform("median")
    f["r_amount_pct_in_cat"] = a.amount_usd.groupby(a.merchant_category, observed=True).rank(pct=True)
    f["r_dist_pct_in_channel"] = a.distance_from_home_km.groupby(a.channel, observed=True).rank(pct=True)
    n = len(X)
    return f.iloc[:n].set_index(X.index), f.iloc[n:].set_index(X_test.index)


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    f_tr, f_te = ratio_features(X, X_test)
    X, X_test = pd.concat([X, f_tr], axis=1), pd.concat([X_test, f_te], axis=1)
    config = {**XGB_PARAMS, "te_cols": TE_COLS, "helper_te_cols": helper, "ratio_features": list(f_tr.columns)}
    run_cv(EXP_ID, DESCRIPTION, make_xgb_te_fit_predict(XGB_PARAMS, TE_COLS + helper, helper), X, y, X_test, splits, config)
