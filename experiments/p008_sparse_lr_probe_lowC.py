"""p008 - follow-up to p007: p007's best C (0.01) was the smallest tried, so extend the grid down,
and fit e031's model (no sparse block) on the SAME 80/20 split of fold 0's training rows as reference.
Fold 0's scored rows are never touched.

Run: uv run python -m experiments.p008_sparse_lr_probe_lowC
"""

import time

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.features import add_target_encoding
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features
from experiments.e031_logreg_tok_features import build_model as build_e031
from experiments.e037_logreg_sparse_onehot import build_model

if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    tr = splits[0][0]
    a, b = train_test_split(tr, test_size=0.2, stratify=y.iloc[tr], random_state=0)
    Xa, Xb, _ = add_target_encoding(X.iloc[a], y.iloc[a], X.iloc[b], X.iloc[b], TE_COLS + helper, smoothing=20)
    t0 = time.time()
    ref = build_e031(Xa.drop(columns=helper)).fit(Xa.drop(columns=helper), y.iloc[a])
    p = ref.predict_proba(Xb.drop(columns=helper))[:, 1]
    print(f"RESULT e031 reference (C=1, no sparse): inner AUC {roc_auc_score(y.iloc[b], p):.5f}  {time.time() - t0:.0f}s", flush=True)
    for C in [0.001, 0.003, 0.01]:
        t0 = time.time()
        m = build_model(Xa, helper, C).fit(Xa, y.iloc[a])
        p = m.predict_proba(Xb)[:, 1]
        print(f"RESULT C={C}: inner AUC {roc_auc_score(y.iloc[b], p):.5f}  {time.time() - t0:.0f}s", flush=True)
