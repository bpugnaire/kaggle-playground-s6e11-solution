"""t004 - tuning job (not an experiment): squeeze the logistic regression (GLM, e031/e033) on e017's features.

A GLM has no depth to tune, so the levers are how its inputs are built, plus regularisation:
- TE smoothing (how strongly rare values are pulled to the overall fraud rate): 5 ... 200;
- TE inner folds for the training rows (5 or 10): with more inner folds a training row's encoding is
  computed from more rows, so it looks more like the encodings of valid/test rows (fitted on all
  training rows). This mismatch may be why pseudo-labelled test rows helped (e042);
- C (L2 strength) and whether the raw standardised numerics stay in.
Grid search (small enough to try everything). Same split as t003: fold 0's TRAINING rows, 80/20
inner split (random_state=0); the scored fold 0 rows are never touched.

Usage: uv run python -m experiments.t004_tune_glm
Writes artifacts/t004_tune_glm/grid.csv and best.json.
"""

import itertools
import json
import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from common.cv import ARTIFACTS
from common.features import add_target_encoding
from common.feature_sets import TE_COLS
from common.feature_sets import load_e017_features
from experiments.e031_logreg_tok_features import _logit

OUT = ARTIFACTS / "t004_tune_glm"
SMOOTHING = [5, 10, 20, 50, 100, 200]
N_INNER = [5, 10]
CS = [0.03, 0.1, 0.3, 1, 3]
RAW_LINEAR = [True, False]


def build(X, C, raw_linear):
    te = [c for c in X.columns if c.startswith("te_")]
    rest = [c for c in X.columns if c not in te]
    one_hot = [c for c in rest if str(X[c].dtype) == "category" or X[c].nunique() <= 25]
    linear = [c for c in rest if c not in one_hot]
    parts = [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), one_hot),
             ("te_logit", make_pipeline(FunctionTransformer(_logit), StandardScaler()), te)]
    if raw_linear:
        parts.append(("linear", StandardScaler(), linear))
    return make_pipeline(ColumnTransformer(parts), LogisticRegression(C=C, max_iter=3000))


if __name__ == "__main__":
    X, y, _, splits, helper = load_e017_features()
    tr0 = splits[0][0]
    X_a0, X_b0, y_a, y_b = train_test_split(X.iloc[tr0], y.iloc[tr0], test_size=0.2, stratify=y.iloc[tr0], random_state=0)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for s, k in itertools.product(SMOOTHING, N_INNER):
        X_a, X_b, _ = add_target_encoding(X_a0, y_a, X_b0, X_b0.iloc[:1], TE_COLS + helper, smoothing=s, n_inner=k)
        X_a, X_b = X_a.drop(columns=helper), X_b.drop(columns=helper)
        for C, raw in itertools.product(CS, RAW_LINEAR):
            auc = roc_auc_score(y_b, build(X_a, C, raw).fit(X_a, y_a).predict_proba(X_b)[:, 1])
            rows.append({"smoothing": s, "n_inner": k, "C": C, "raw_linear": raw, "auc": auc})
            print(f"[glm] smoothing {s:3d} inner {k:2d} C {C:5} raw {raw!s:5}: AUC {auc:.5f} | {time.time() - t0:.0f}s",
                  flush=True)
    grid = pd.DataFrame(rows).sort_values("auc", ascending=False)
    grid.to_csv(OUT / "grid.csv", index=False)
    ref = grid.query("smoothing == 20 and n_inner == 5 and C == 1 and raw_linear").auc.iloc[0]
    best = {**grid.iloc[0].to_dict(), "e031_settings_auc": ref, "features": "e017",
            "tuned_on": "fold 0 training rows, stratified 80/20 inner split (random_state=0)"}
    (OUT / "best.json").write_text(json.dumps(best, indent=2, default=str))
    print(grid.head(10).to_string(index=False))
    print(f"RESULT {json.dumps(best, default=str)}", flush=True)
