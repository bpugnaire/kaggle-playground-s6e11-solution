"""p005 - probe (not an experiment): does fine-tuning TabPFN-3.5 / TabICLv2 on our data help?

e002/e003 used the pretrained models as they are (in-context learning only). Both packages can also
fine-tune the transformer's weights on one dataset (tabpfn.finetuning.FinetunedTabPFNClassifier,
tabicl._finetune.FinetunedTabICLClassifier). This probe measures the gain and the cost on fold 0:
- GPU 0: TabPFN-3.5. Context pool = 100k stratified fold-0 training rows (as e003). Compare
  pretrained vs fine-tuned on the same 10k fold-0 validation rows as p003 (p003 pretrained: 0.92463).
- GPU 1: TabICLv2. Context = 25k stratified fold-0 training rows (as e002). Same comparison.
No leakage: fine-tuning and its early stopping use only fold-0 TRAINING rows (each wrapper holds out
validation_split_ratio of them); the 10k scored rows come from fold 0's validation part.
Each fine-tune stops after TIME_LIMIT_S.

Run on Kaggle: uv run python -m common.kaggle_kernel push experiments/p005_tfm_finetune_probe.py
"""

import logging
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import basic_features, load_data
from common.tfm import predict_in_chunks, sample_context, tabpfn_model_path

KAGGLE_PIP = ["tabpfn==9.2.0", "tabicl==2.2.0"]
KAGGLE_DATASETS = ["bpugnaire/s6e11-tabpfn-3-5-weights"]  # = common.tfm.TABPFN_DATASET
KAGGLE_GPU = "NvidiaTeslaT4"
KAGGLE_MERGE = False

N_PRED = 10_000
TIME_LIMIT_S = 45 * 60


def report(label, p, y_true, t0):
    print(f"RESULT {label}: AUC {roc_auc_score(y_true, p):.5f} ({time.time() - t0:.0f}s, "
          f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)


def run_tabpfn(X_tr, y_tr, X_q, y_q):
    from tabpfn import TabPFNClassifier
    from tabpfn.finetuning import FinetunedTabPFNClassifier

    X_ctx, y_ctx = sample_context(X_tr, y_tr, 100_000, seed=0)
    path = tabpfn_model_path()
    t0 = time.time()
    base = TabPFNClassifier(fit_mode="fit_with_cache", ignore_pretraining_limits=True, random_state=0, model_path=path)
    base.fit(X_ctx, y_ctx)
    report("tabpfn pretrained ctx=100k", predict_in_chunks(base, X_q, 5_000, "pretrained"), y_q, t0)
    del base
    torch.cuda.empty_cache()

    t0 = time.time()
    ft = FinetunedTabPFNClassifier(device="cuda", epochs=30, time_limit=TIME_LIMIT_S, random_state=0,
                                   n_inference_subsample_samples=100_000,
                                   extra_classifier_kwargs={"model_path": path, "ignore_pretraining_limits": True})
    ft.fit(X_ctx, y_ctx)
    print(f"RESULT tabpfn fine-tune took {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    report("tabpfn fine-tuned ctx=100k", predict_in_chunks(ft, X_q, 5_000, "finetuned"), y_q, t0)


def run_tabicl(X_tr, y_tr, X_q, y_q):
    from tabicl import TabICLClassifier
    from tabicl._finetune import FinetunedTabICLClassifier

    X_ctx, y_ctx = sample_context(X_tr, y_tr, 25_000, seed=0)
    t0 = time.time()
    base = TabICLClassifier(n_estimators=8, kv_cache=True, random_state=0)
    base.fit(X_ctx, y_ctx)
    report("tabicl pretrained ctx=25k", predict_in_chunks(base, X_q, 5_000, "pretrained"), y_q, t0)
    del base
    torch.cuda.empty_cache()

    t0 = time.time()
    ft = FinetunedTabICLClassifier(epochs=30, time_limit=TIME_LIMIT_S, device="cuda", random_state=0, verbose=True)
    ft.fit(X_ctx, y_ctx)
    print(f"RESULT tabicl fine-tune took {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    report("tabicl fine-tuned ctx=25k", predict_in_chunks(ft, X_q, 5_000, "finetuned"), y_q, t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    worker, n_workers = int(os.environ.get("S6E11_WORKER", 0)), int(os.environ.get("S6E11_N_WORKERS", 1))
    jobs = [run_tabpfn, run_tabicl] if n_workers == 1 else [[run_tabpfn, run_tabicl][worker]]

    train, test, splits = load_data()
    X, y, _ = basic_features(train, test)
    tr, va = splits[0]
    q = np.random.default_rng(0).choice(va, N_PRED, replace=False)  # same 10k rows as p003
    for job in jobs:
        try:
            job(X.iloc[tr], y.iloc[tr], X.iloc[q], y.iloc[q])
        except Exception as e:
            print(f"RESULT {job.__name__}: failed with {type(e).__name__}: {str(e)[:400]}", flush=True)
