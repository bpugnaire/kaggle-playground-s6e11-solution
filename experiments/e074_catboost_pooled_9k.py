"""e074 - e071 (CatBoost on e063's features, CPU) with 3x the trees: 8979 instead of 2993 (lr 0.032).

Parent: e071 (CV 0.95042). One change: iterations 2993 -> 8979.
Why: with the same features CatBoost is 0.0006 behind XGBoost (e070) on every fold. CatBoost grows symmetric
(oblivious) trees: each level uses ONE split for the whole level, so a depth-3 tree is much less flexible than an
XGBoost depth-2-to-3 tree and it may need many more trees. e048's 2993 trees were tuned on a GPU, whose CatBoost
differs from the CPU one. The AUC after 3k / 6k trees is printed per fold only as a diagnostic (to see where the
curve flattens); the reported score always uses all 8979 trees (no choice made on the scored fold).

Run: uv run python -m experiments.e074_catboost_pooled_9k
"""

from sklearn.metrics import roc_auc_score

from common.cv import run_cv
from common.models import make_pooled_tree_fit_predict
from experiments.e063_lgbm_pooled_tokens import load_features
from experiments.e071_catboost_pooled_features import PARAMS as E071

EXP_ID = "e074_catboost_pooled_9k"
DESCRIPTION = "e071 CatBoost (CPU, e063 inputs) with 8979 trees instead of 2993 (lr 0.032)"
PARAMS = {**E071, "iterations": 8979}


class CatWithCurve:
    """CatBoostClassifier wrapper that also remembers the validation AUC after 1/3 and 2/3 of the trees."""

    def __init__(self, X_tr, seed):
        from catboost import CatBoostClassifier
        cats = [c for c in X_tr.columns if str(X_tr[c].dtype) == "category"]
        self.m = CatBoostClassifier(**PARAMS, task_type="CPU", thread_count=-1, random_seed=seed, verbose=False,
                                    cat_features=cats)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        if not hasattr(self, "staged"):  # the first rows predicted are the validation rows
            n = PARAMS["iterations"]
            self.staged = {k: self.m.predict(X, prediction_type="RawFormulaVal", ntree_end=k)
                           for k in (n // 3, 2 * n // 3)}
        return self.m.predict_proba(X)


def make_fit_predict(keys, helper, groups):
    models = []

    def make(X_tr, seed):
        models.append(CatWithCurve(X_tr, seed))
        return models[-1]

    inner = make_pooled_tree_fit_predict(make, keys, helper, groups)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        p_va, p_te = inner(X_tr, y_tr, X_va, y_va, X_test, seed)
        curve = {k: roc_auc_score(y_va, z) for k, z in models[-1].staged.items()}
        print(f"  diagnostic curve: {curve} | all {PARAMS['iterations']} trees: {roc_auc_score(y_va, p_va):.5f}",
              flush=True)
        return p_va, p_te
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, keys, helper, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(keys, helper, groups), X, y, X_test, splits,
           {**PARAMS, "features": "e063 inputs", "device": "CPU", "te_keys": keys, "pooled_groups": groups})
