"""e002 - TabICLv2 baseline (tabular foundation model), raw features.

Parent: e001 (same features, different model family).
Hypothesis: a TFM gives a different kind of model from GBDTs (in-context
learning instead of trees). Even if its CV is a bit lower than LightGBM, it
should be less correlated with it and so useful in the ensemble later.

Setup:
- tabicl 2.2.0, default checkpoint tabicl-classifier-v2-20260212, default settings.
- Context = stratified sample of N_CONTEXT rows from the 4 training folds
  (size chosen from probe p001 so a 5-fold run fits in a Kaggle session).
- kv_cache=True: the context is encoded once in fit(), then predictions in
  chunks reuse it.

Run on Kaggle: uv run python -m common.kaggle_kernel push experiments/e002_tabicl_baseline.py
"""

from common.cv import run_cv
from common.data import basic_features, load_data
from common.tfm import predict_in_chunks, sample_context

KAGGLE_PIP = ["tabicl==2.2.0"]
KAGGLE_GPU = "NvidiaTeslaT4"

EXP_ID = "e002_tabicl_baseline"
N_CONTEXT = 25_000  # p001: 1,737 rows/s on a T4; p002: 100k+ needs memory-saving modes that are 40-60x slower, no AUC gain
CONFIG = {
    "package": "tabicl==2.2.0",
    "checkpoint": "tabicl-classifier-v2-20260212.ckpt",
    "n_context": N_CONTEXT,
    "n_estimators": 8,
    "kv_cache": True,
    "chunk_size": 5_000,
}
DESCRIPTION = f"TabICLv2, raw features, {N_CONTEXT // 1000}k-row context"


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    from tabicl import TabICLClassifier

    X_ctx, y_ctx = sample_context(X_tr, y_tr, N_CONTEXT, seed)
    model = TabICLClassifier(n_estimators=CONFIG["n_estimators"], kv_cache=True, random_state=seed)
    model.fit(X_ctx, y_ctx)
    p_va = predict_in_chunks(model, X_va, CONFIG["chunk_size"], label="valid")
    p_te = predict_in_chunks(model, X_test, CONFIG["chunk_size"], label="test")
    return p_va, p_te


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
