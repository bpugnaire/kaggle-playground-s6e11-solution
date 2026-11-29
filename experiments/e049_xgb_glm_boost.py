"""e049 - "GLM boost": the tuned shallow XGBoost (e043) starts from a logistic regression's prediction.

Parent: e043 (CV 0.95072). One change: XGBoost's starting score (base_margin) = the logit of e031's logistic
regression on the same features, instead of the overall fraud rate. The GLM captures the additive part of the
signal; the depth-2 trees then only learn what it misses (interactions, non-linear bits).
Why: the top public S6E11 notebooks (megayak, goodpjw2008 Part 6, alexchilton) report it as the best single
model: GLM 0.95051, 4-leaf trees 0.95069, trees started from the GLM 0.95140 (research/s6e11_public.md).
Our e020 (XGBoost on a GAM margin) failed, but with e004's bigger settings; this retries with tiny tuned trees
and the LR on the encodings.

No leakage, inside each outer fold:
- target encodings as e043 (training rows: inner folds; valid/test: all training rows);
- GLM logit for the TRAINING rows = out-of-fold over an inner 5-fold split (a row's own label never shapes its
  starting score); for valid/test rows = the GLM fitted on all training rows;
- number of trees chosen by early stopping on a 10% split of the TRAINING rows (the trees learn a residual,
  so e043's 3388 trees would be far too many).

Run: uv run python -m experiments.e049_xgb_glm_boost
"""

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from common.cv import run_cv
from common.feature_sets import TE_COLS, load_e017_features
from common.features import add_target_encoding
from experiments.e031_logreg_tok_features import build_model as build_glm
from experiments.e043_xgb_tuned_shallow import PARAMS as XGB

EXP_ID = "e049_xgb_glm_boost"
DESCRIPTION = "e043 XGBoost (depth 2) boosted from e031's GLM logit (base_margin), early stopping on 10% of train"
PARAMS = {**XGB, "n_estimators": 10000, "early_stopping_rounds": 300, "eval_metric": "auc", "n_jobs": 8}


def glm_logits(X_tr, y_tr, others, seed):
    """Inner out-of-fold GLM logits for the training rows, and the full-fold GLM's logits for `others`."""
    z_tr = np.empty(len(X_tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X_tr, y_tr):
        z_tr[b] = build_glm(X_tr.iloc[a]).fit(X_tr.iloc[a], y_tr.iloc[a]).decision_function(X_tr.iloc[b])
    glm = build_glm(X_tr).fit(X_tr, y_tr)
    return z_tr, [glm.decision_function(X) for X in others]


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        z_tr, (z_va, z_te) = glm_logits(X_tr, y_tr, [X_va, X_test], seed)
        a, b = train_test_split(np.arange(len(X_tr)), test_size=0.1, stratify=y_tr, random_state=seed)
        model = xgb.XGBClassifier(**PARAMS, random_state=seed)
        model.fit(X_tr.iloc[a], y_tr.iloc[a], base_margin=z_tr[a],
                  eval_set=[(X_tr.iloc[b], y_tr.iloc[b])], base_margin_eval_set=[z_tr[b]], verbose=False)
        print(f"  GLM alone on valid: AUC {roc_auc_score(y_va, z_va):.5f}; "
              f"trees used {model.best_iteration + 1}", flush=True)
        sig = lambda s: 1 / (1 + np.exp(-s))
        return (sig(model.predict(X_va, base_margin=z_va, output_margin=True)),
                sig(model.predict(X_test, base_margin=z_te, output_margin=True)))
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits,
           {**PARAMS, "features": "e017", "helper_te_cols": helper, "base_margin": "e031 GLM logit (inner OOF on train)",
            "early_stopping": "10% of training rows"})
