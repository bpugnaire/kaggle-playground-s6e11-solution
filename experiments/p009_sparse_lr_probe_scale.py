"""p009 - follow-up to p007/p008: keep C=1 for the dense inputs (as e031) and give the sparse one-hot
block its own, stronger penalty by scaling its columns (effective C = SPARSE_SCALE^2). Same 80/20 split
of fold 0's training rows as p007/p008 (e031 reference there: 0.95348). Fold 0's scored rows untouched.

Run: uv run python -m experiments.p009_sparse_lr_probe_scale
"""

import time

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.features import add_target_encoding
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features
from experiments.e037_logreg_sparse_onehot import build_model

if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    tr = splits[0][0]
    a, b = train_test_split(tr, test_size=0.2, stratify=y.iloc[tr], random_state=0)
    Xa, Xb, _ = add_target_encoding(X.iloc[a], y.iloc[a], X.iloc[b], X.iloc[b], TE_COLS + helper, smoothing=20)
    for scale in [0.03, 0.1, 0.3]:
        t0 = time.time()
        m = build_model(Xa, helper, 1.0, scale).fit(Xa, y.iloc[a])
        p = m.predict_proba(Xb)[:, 1]
        print(f"RESULT scale={scale} (sparse eff. C={scale**2:g}): inner AUC {roc_auc_score(y.iloc[b], p):.5f}  "
              f"{time.time() - t0:.0f}s  converged={m[-1].n_iter_[0] < 3000}", flush=True)
