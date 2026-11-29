"""e050 - e043 (tuned shallow XGBoost) with target encodings averaged over 3 inner-fold seeds.

Parent: e043 (CV 0.95072). One change: each TRAINING row's target encoding is the mean of 3 encodings, each
computed with a different random inner 5-fold split (common.features.add_target_encoding_bagged). Valid/test
encodings are unchanged (they always use all training rows).
Why: a training row's encoding comes from one random 80% of the other training rows, a noisy estimate for
values seen only a few times. Public S6E11 notebooks report +0.0002 (755149) and LightGBM 0.95052 -> 0.95066
(alexchilton) from averaging 3-5 seeds. It also brings the training rows' encodings closer to the valid/test
ones (which come from all training rows).

Run: uv run python -m experiments.e050_xgb_tuned_te_seedbag
"""

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.features import add_target_encoding_bagged
from experiments.e043_xgb_tuned_shallow import PARAMS

EXP_ID = "e050_xgb_tuned_te_seedbag"
DESCRIPTION = "e043 with training-row target encodings averaged over 3 inner-fold seeds"
SEEDS = (0, 1, 2)


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding_bagged(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20,
                                                        seeds=SEEDS)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        model = xgb.XGBClassifier(**{**PARAMS, "n_jobs": 8}, random_state=seed).fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits,
           {**PARAMS, "n_jobs": 8, "features": "e017", "helper_te_cols": helper, "te_seeds": list(SEEDS)})
