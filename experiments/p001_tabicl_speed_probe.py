"""p001 - probe (not an experiment): how fast is TabICLv2 on a Kaggle T4?

Question: which context size (number of training rows the model looks at) is
affordable for a full 5-fold run? A full run predicts 5 x (140k valid + 300k test)
= 2.2M rows, so the predict speed (rows/s) decides everything.

For each context size: fit on fold 0's training rows (stratified sample),
predict 20k rows of fold 0's validation set, report time, rows/s, GPU memory
and the AUC on those 20k rows. Doesn't write artifacts or results.md.

Run on Kaggle: uv run python -m common.kaggle_kernel push experiments/p001_tabicl_speed_probe.py
"""

import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import basic_features, load_data
from common.tfm import predict_in_chunks, sample_context

KAGGLE_PIP = ["tabicl==2.2.0"]
KAGGLE_GPU = "NvidiaTeslaT4"

CONTEXT_SIZES = [25_000, 100_000, 250_000, 559_968]
N_PRED = 20_000
FULL_RUN_ROWS = 5 * (139_992 + 299_984)

if __name__ == "__main__":
    from tabicl import TabICLClassifier

    train, test, splits = load_data()
    X, y, _ = basic_features(train, test)
    tr, va = splits[0]
    va_sample = np.random.default_rng(0).choice(va, N_PRED, replace=False)

    for n_ctx in CONTEXT_SIZES:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            X_ctx, y_ctx = sample_context(X.iloc[tr], y.iloc[tr], n_ctx, seed=0)
            model = TabICLClassifier(kv_cache=True, random_state=0)
            t0 = time.time()
            model.fit(X_ctx, y_ctx)
            fit_s = time.time() - t0
            t0 = time.time()
            p = predict_in_chunks(model, X.iloc[va_sample], chunk_size=5_000, label=f"ctx={n_ctx}")
            rate = N_PRED / (time.time() - t0)
            auc = roc_auc_score(y.iloc[va_sample], p)
            gb = torch.cuda.max_memory_allocated() / 1e9
            est_h = (FULL_RUN_ROWS / rate + 5 * fit_s) / 3600
            print(f"RESULT ctx={n_ctx:>7} fit={fit_s:6.0f}s predict={rate:7.0f} rows/s peak_gpu={gb:5.1f}GB "
                  f"AUC={auc:.5f} -> full 5-fold run ~{est_h:.1f} h", flush=True)
            del model
            if est_h > 9:
                print("RESULT stopping: larger contexts won't fit in a 12 h Kaggle session")
                break
        except torch.OutOfMemoryError as e:
            print(f"RESULT ctx={n_ctx} out of GPU memory: {str(e)[:200]}")
            break
