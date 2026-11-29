"""p007 - probe (not an experiment): cost and regularisation for a sparse one-hot logistic regression.

Uses ONLY fold 0's training rows: splits them 80/20 (stratified, seed 0), fits e031's model plus a
sparse one-hot block (a weight per exact value of every numeric column and per part/token key,
values seen < MIN_FREQ times merged into one "rare" bucket) for a few C values, reports inner AUC
and fit time. The scored fold 0 is never touched, so picking C here is leakage-free.

Run: uv run python -m experiments.p007_sparse_lr_probe
"""

import time

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.features import add_target_encoding
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features
from experiments.e037_logreg_sparse_onehot import build_model, sparse_cols

if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    tr = splits[0][0]
    a, b = train_test_split(tr, test_size=0.2, stratify=y.iloc[tr], random_state=0)
    Xa, Xb, _ = add_target_encoding(X.iloc[a], y.iloc[a], X.iloc[b], X.iloc[b], TE_COLS + helper, smoothing=20)
    print("sparse cols:", {c: X[c].nunique() for c in sparse_cols(X, helper)}, flush=True)
    for C in [0.01, 0.03, 0.1, 0.3, 1.0]:
        t0 = time.time()
        m = build_model(Xa, helper, C).fit(Xa, y.iloc[a])
        p = m.predict_proba(Xb)[:, 1]
        n = m[0].transform(Xb[:5]).shape[1]
        print(f"RESULT C={C}: inner AUC {roc_auc_score(y.iloc[b], p):.5f}  {n} inputs  {time.time() - t0:.0f}s", flush=True)
