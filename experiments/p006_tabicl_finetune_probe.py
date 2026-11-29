"""p006 - probe: TabICLv2 fine-tuning alone (p005's TabICL half ran out of GPU memory).

p005 first ran the pretrained TabICL (AUC 0.91971 on the 10k fold-0 rows, peak 10.4 GB), then
fine-tuning in the same process ran out of memory. Here: fine-tuning only, in a fresh process with
the whole T4 free, expandable CUDA segments, and the same 25k context / 10k scored rows as p005.
Fine-tuning and its early stopping use only fold-0 training rows.

Run on Kaggle: uv run python -m common.kaggle_kernel push experiments/p006_tabicl_finetune_probe.py
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import logging  # noqa: E402

import numpy as np  # noqa: E402

from common.data import basic_features, load_data  # noqa: E402

KAGGLE_PIP = ["tabicl==2.2.0"]
KAGGLE_GPU = "NvidiaTeslaT4"
KAGGLE_PARALLEL = False
KAGGLE_MERGE = False

if __name__ == "__main__":
    import time

    import torch
    from sklearn.metrics import roc_auc_score
    from tabicl._finetune import FinetunedTabICLClassifier

    from common.tfm import predict_in_chunks, sample_context

    # self-contained on purpose: the Kaggle bundle only ships this experiment file (not p005)
    N_PRED, TIME_LIMIT_S = 10_000, 45 * 60

    def report(label, p, y_true, t0):
        print(f"RESULT {label}: AUC {roc_auc_score(y_true, p):.5f} ({time.time() - t0:.0f}s, "
              f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    train, test, splits = load_data()
    X, y, _ = basic_features(train, test)
    tr, va = splits[0]
    q = np.random.default_rng(0).choice(va, N_PRED, replace=False)
    X_ctx, y_ctx = sample_context(X.iloc[tr], y.iloc[tr], 25_000, seed=0)
    for max_data in (10_000, 5_000):
        ft = None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            ft = FinetunedTabICLClassifier(epochs=30, time_limit=TIME_LIMIT_S, device="cuda", random_state=0,
                                           max_data_size=max_data, verbose=True)
            ft.fit(X_ctx, y_ctx)
            print(f"RESULT tabicl fine-tune max_data_size={max_data} took {time.time() - t0:.0f}s", flush=True)
            t0 = time.time()
            report(f"tabicl fine-tuned ctx=25k max_data_size={max_data}", predict_in_chunks(ft, X.iloc[q], 2_000, "finetuned"), y.iloc[q], t0)
            break
        except torch.OutOfMemoryError as e:
            print(f"RESULT tabicl max_data_size={max_data}: out of memory ({str(e)[:100]}), trying smaller", flush=True)
            del ft
