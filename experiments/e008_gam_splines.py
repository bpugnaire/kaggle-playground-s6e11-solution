"""e008 - GAM: logistic regression on one smooth curve per column, raw features.

Parent: e001 (same raw columns, different model family).
Hypothesis: the depth scan (plan.md, 2026-11-02) showed XGBoost with depth-1 trees, which can't
combine columns, is only ~0.001 below the best depth. So a model that is *exactly* "a sum of one
curve per column" should score close to the GBDTs while making different mistakes
(smooth curves instead of step functions), which is what the ensemble needs.

Model (a GAM = generalized additive model):
- numeric columns with many values -> B-spline basis (a flexible smooth curve per column),
  knots at quantiles so dense regions get more flexibility;
- low-cardinality numeric columns (<= 25 values, e.g. cvv_retry_count, hour) and text columns
  -> one-hot (a separate weight per value);
- an L2-regularised logistic regression adds everything up in log-odds space.
No interactions at all, by design.

Run: uv run python -m experiments.e008_gam_splines
"""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from common.cv import run_cv
from common.data import basic_features, load_data

EXP_ID = "e008_gam_splines"
DESCRIPTION = "GAM: logistic regression on splines (numeric) + one-hot, no interactions"
CONFIG = {
    "spline_n_knots": 12,
    "spline_degree": 3,
    "spline_knots": "quantile",
    "onehot_max_unique": 25,
    "C": 1.0,
    "max_iter": 2000,
}


def build_model(X):
    one_hot = [c for c in X.columns if str(X[c].dtype) == "category" or X[c].nunique() <= CONFIG["onehot_max_unique"]]
    splines = [c for c in X.columns if c not in one_hot]
    prep = ColumnTransformer([
        ("spline", SplineTransformer(n_knots=CONFIG["spline_n_knots"], degree=CONFIG["spline_degree"],
                                     knots=CONFIG["spline_knots"], extrapolation="constant"), splines),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), one_hot),
    ])
    lr = LogisticRegression(C=CONFIG["C"], max_iter=CONFIG["max_iter"])
    return make_pipeline(prep, StandardScaler(), lr)


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    model = build_model(X_tr).fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
