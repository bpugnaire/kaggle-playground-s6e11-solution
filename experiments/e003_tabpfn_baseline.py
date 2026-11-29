"""e003 - TabPFN-3.5 baseline (tabular foundation model), raw features.

Parent: e001 (same features, different model family). Sibling of e002 (TabICL).
Hypothesis: TabPFN-3.5 was the strongest TFM in S6E10 (OOF 0.96115, above tuned
XGBoost) and got the largest single weight in several stacks. Expect it to be
our most useful ensemble member among the baselines.

Setup:
- tabpfn 9.2.0, default model TabPFN-3.5, default settings.
- Context = stratified sample of N_CONTEXT training-fold rows.
- fit_mode="fit_with_cache": encode the context once, reuse it for every chunk.

Weights: on Kaggle they come from our private dataset (see common/tfm.py), so no
licence token is needed in the kernel. The licence was accepted at https://ux.priorlabs.ai.

Run on Kaggle: uv run python -m common.kaggle_kernel push experiments/e003_tabpfn_baseline.py
"""

from common.cv import run_cv
from common.data import basic_features, load_data
from common.tfm import predict_in_chunks, sample_context, tabpfn_model_path

KAGGLE_PIP = ["tabpfn==9.2.0"]
KAGGLE_DATASETS = ["bpugnaire/s6e11-tabpfn-3-5-weights"]  # = common.tfm.TABPFN_DATASET
KAGGLE_GPU = "NvidiaTeslaT4"

EXP_ID = "e003_tabpfn_baseline"
N_CONTEXT = 100_000  # p003: 119 rows/s, AUC 0.9246 on 10k rows (25k: 0.9190), ~3.7 h on 2 T4s; 250k runs out of GPU memory
CONFIG = {
    "package": "tabpfn==9.2.0",
    "model": "TabPFN-3.5 (default)",
    "n_context": N_CONTEXT,
    "fit_mode": "fit_with_cache",
    "chunk_size": 5_000,
}
DESCRIPTION = f"TabPFN-3.5, raw features, {N_CONTEXT // 1000}k-row context"


def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
    from tabpfn import TabPFNClassifier

    X_ctx, y_ctx = sample_context(X_tr, y_tr, N_CONTEXT, seed)
    model = TabPFNClassifier(fit_mode="fit_with_cache", ignore_pretraining_limits=True, random_state=seed,
                             model_path=tabpfn_model_path())
    model.fit(X_ctx, y_ctx)
    p_va = predict_in_chunks(model, X_va, CONFIG["chunk_size"], label="valid")
    p_te = predict_in_chunks(model, X_test, CONFIG["chunk_size"], label="test")
    return p_va, p_te


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    run_cv(EXP_ID, DESCRIPTION, fit_predict, X, y, X_test, splits, CONFIG)
