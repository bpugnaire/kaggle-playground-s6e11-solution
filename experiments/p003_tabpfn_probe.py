"""p003 - probe (not an experiment): TabPFN-3.5 speed and memory on a Kaggle T4.

p002's TabPFN half never ran (no licence token in the kernel). Now the weights come from
our private dataset, so no token is needed.

Both GPUs at once, each one testing growing context sizes:
- GPU 0: fit_mode="fit_with_cache" (encode context once; fast predict, more memory)
- GPU 1: fit_mode="fit_preprocessors" (default; less memory, context re-processed per chunk)
For each: fit on fold 0's training rows (stratified sample), predict N_PRED validation rows,
report speed, peak memory, AUC and the estimated 5-fold time on 2 GPUs. A GPU stops trying
bigger contexts once a full run would take more than MAX_RUN_H hours.
"""

import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import basic_features, load_data
from common.tfm import predict_in_chunks, sample_context, tabpfn_model_path

KAGGLE_PIP = ["tabpfn==9.2.0"]
KAGGLE_DATASETS = ["bpugnaire/s6e11-tabpfn-3-5-weights"]  # = common.tfm.TABPFN_DATASET
KAGGLE_GPU = "NvidiaTeslaT4"
KAGGLE_MERGE = False

N_PRED = 10_000
ROWS_PER_FOLD = 139_992 + 299_984
MAX_RUN_H = 8
CONFIGS = {
    0: [(25_000, "fit_with_cache", 5_000), (100_000, "fit_with_cache", 5_000), (250_000, "fit_with_cache", 5_000), (559_968, "fit_with_cache", 5_000)],
    1: [(50_000, "fit_preprocessors", 10_000), (150_000, "fit_preprocessors", 10_000), (559_968, "fit_preprocessors", 10_000)],
}

if __name__ == "__main__":
    from tabpfn import TabPFNClassifier

    worker = int(os.environ.get("S6E11_WORKER", 0))
    configs = CONFIGS[worker] if int(os.environ.get("S6E11_N_WORKERS", 1)) > 1 else CONFIGS[0] + CONFIGS[1]
    model_path = tabpfn_model_path()
    print(f"RESULT model_path={model_path}", flush=True)

    train, test, splits = load_data()
    X, y, _ = basic_features(train, test)
    tr, va = splits[0]
    va_sample = np.random.default_rng(0).choice(va, N_PRED, replace=False)

    for n_ctx, fit_mode, chunk in configs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        label = f"tabpfn ctx={n_ctx} fit_mode={fit_mode} chunk={chunk}"
        model = None
        try:
            X_ctx, y_ctx = sample_context(X.iloc[tr], y.iloc[tr], n_ctx, seed=0)
            model = TabPFNClassifier(fit_mode=fit_mode, ignore_pretraining_limits=True, random_state=0, model_path=model_path)
            t0 = time.time()
            model.fit(X_ctx, y_ctx)
            fit_s = time.time() - t0
            t0 = time.time()
            p = predict_in_chunks(model, X.iloc[va_sample], chunk_size=chunk, label=label)
            rate = N_PRED / (time.time() - t0)
            est_h = 3 * (ROWS_PER_FOLD / rate + fit_s) / 3600
            print(f"RESULT {label}: fit={fit_s:.0f}s predict={rate:.0f} rows/s peak_gpu={torch.cuda.max_memory_allocated() / 1e9:.1f}GB "
                  f"AUC={roc_auc_score(y.iloc[va_sample], p):.5f} -> 5-fold on 2 GPUs ~{est_h:.1f} h", flush=True)
            if est_h > MAX_RUN_H:
                print(f"RESULT {label}: too slow for a full run, not trying bigger contexts on this GPU", flush=True)
                break
        except torch.OutOfMemoryError as e:
            print(f"RESULT {label}: out of GPU memory ({str(e)[:120]})", flush=True)
            break
        except Exception as e:
            print(f"RESULT {label}: failed with {type(e).__name__}: {str(e)[:300]}", flush=True)
        finally:
            del model
