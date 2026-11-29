"""p002 - probe (not an experiment): how big a context fits on a T4, for TabICL and TabPFN?

p001 found TabICL with a 25k context at 1,737 rows/s (AUC 0.930 on 20k rows, peak 10.4 GB),
but 100k ran out of GPU memory. The peak came from processing 8 ensemble members
x 5,000 rows at once with the full KV cache, not from the context itself.

This probe uses both T4s at once (one process per GPU):
- GPU 0: TabICL with memory-saving settings (kv_cache="repr", batch_size=1, CPU offload)
- GPU 1: TabPFN-3.5 at growing context sizes

For each config: fit on fold 0's training rows (stratified sample), predict N_PRED rows
of fold 0's validation set, report speed, peak memory, AUC and estimated full-run hours
(with 2 GPUs a 5-fold run costs ~3 folds of time). An OOM skips that config.
"""

import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import basic_features, load_data
from common.tfm import predict_in_chunks, sample_context

KAGGLE_PIP = ["tabicl==2.2.0", "tabpfn==9.2.0"]
KAGGLE_SECRETS = ["TABPFN_TOKEN"]
KAGGLE_GPU = "NvidiaTeslaT4"
KAGGLE_MERGE = False

N_PRED = 10_000
ROWS_PER_FOLD = 139_992 + 299_984  # one validation fold + the test set
TIME_BUDGET_S = 3 * 3600

TABICL_CONFIGS = [  # (context, constructor kwargs, chunk size)
    (100_000, dict(kv_cache="repr", batch_size=1), 5_000),
    (100_000, dict(kv_cache=False, batch_size=1, offload_mode="cpu"), 20_000),
    (250_000, dict(kv_cache="repr", batch_size=1, offload_mode="cpu"), 5_000),
    (559_968, dict(kv_cache="repr", batch_size=1, offload_mode="cpu"), 5_000),
]
TABPFN_CONFIGS = [
    (25_000, dict(fit_mode="fit_with_cache"), 5_000),
    (100_000, dict(fit_mode="fit_with_cache"), 5_000),
    (100_000, dict(fit_mode="fit_preprocessors"), 10_000),
    (250_000, dict(fit_mode="fit_preprocessors"), 10_000),
    (559_968, dict(fit_mode="fit_preprocessors"), 10_000),
]


def make_model(name, kwargs):
    if name == "tabicl":
        from tabicl import TabICLClassifier

        return TabICLClassifier(random_state=0, **kwargs)
    from tabpfn import TabPFNClassifier

    return TabPFNClassifier(random_state=0, ignore_pretraining_limits=True, **kwargs)


if __name__ == "__main__":
    worker = int(os.environ.get("S6E11_WORKER", 0))
    name, configs = ("tabicl", TABICL_CONFIGS) if worker == 0 else ("tabpfn", TABPFN_CONFIGS)

    train, test, splits = load_data()
    X, y, _ = basic_features(train, test)
    tr, va = splits[0]
    va_sample = np.random.default_rng(0).choice(va, N_PRED, replace=False)
    start = time.time()

    for n_ctx, kwargs, chunk in configs:
        if time.time() - start > TIME_BUDGET_S:
            print(f"RESULT {name} time budget used, skipping the rest")
            break
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        label = f"{name} ctx={n_ctx} {kwargs} chunk={chunk}"
        try:
            X_ctx, y_ctx = sample_context(X.iloc[tr], y.iloc[tr], n_ctx, seed=0)
            model = make_model(name, kwargs)
            t0 = time.time()
            model.fit(X_ctx, y_ctx)
            fit_s = time.time() - t0
            t0 = time.time()
            p = predict_in_chunks(model, X.iloc[va_sample], chunk_size=chunk, label=label)
            rate = N_PRED / (time.time() - t0)
            gb = torch.cuda.max_memory_allocated() / 1e9
            est_h = 3 * (ROWS_PER_FOLD / rate + fit_s) / 3600
            print(f"RESULT {label}: fit={fit_s:.0f}s predict={rate:.0f} rows/s peak_gpu={gb:.1f}GB "
                  f"AUC={roc_auc_score(y.iloc[va_sample], p):.5f} -> 5-fold on 2 GPUs ~{est_h:.1f} h", flush=True)
        except torch.OutOfMemoryError as e:
            print(f"RESULT {label}: out of GPU memory ({str(e)[:120]})", flush=True)
        except Exception as e:  # report and move on to the next config
            print(f"RESULT {label}: failed with {type(e).__name__}: {str(e)[:300]}", flush=True)
        finally:
            model = None
