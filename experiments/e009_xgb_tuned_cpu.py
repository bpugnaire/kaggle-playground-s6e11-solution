"""e009 - control: e004 (tuned XGBoost) re-run on CPU.

Parent: e004. One change: device. Nothing else.
Why: XGBoost's GPU and CPU "hist" algorithms build slightly different trees. On fold 0,
e004's settings give 0.94401 on a Kaggle T4 and 0.94444 on the Mac CPU (same seed).
That 0.0004 gap is as big as the feature gains we want to measure, so e006/e007
(run on CPU) must be compared with this run, not with e004.

Run: uv run python -m experiments.e009_xgb_tuned_cpu
"""

from common.cv import run_cv
from common.data import basic_features, load_data
from experiments.e004_xgb_tuned import CONFIG as PARENT_CONFIG

EXP_ID = "e009_xgb_tuned_cpu"
DESCRIPTION = "control: e004 tuned XGBoost re-run on CPU (parent for e006/e007)"
CONFIG = {**PARENT_CONFIG, "device": "cpu"}


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    import xgboost as xgb

    model = xgb.XGBClassifier(**CONFIG, random_state=seed)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
