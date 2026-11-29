"""Seed check: is e053's +0.00004 over e051 (hierarchical TE priors) bigger than what changing the seed does?

Re-runs each experiment's own fit_predict on the shared folds with seeds 1, 2, 3 (the seed moves the GLM's
inner folds and XGBoost's row/column sampling; the target-encoding inner split stays fixed). Nothing is saved
as an experiment. Output: pooled CV per seed, and the e053 - e051 gap per seed and per fold.

Run: uv run python -m eda.11_seed_check_hier_te
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.feature_sets import load_e017_features
from experiments import e051_xgb_glm_boost_fixed as e051
from experiments import e053_xgb_glm_boost_hier_te as e053

SEEDS = [1, 2, 3]

if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    Xt = X_test.iloc[:10]  # test predictions are not needed here
    models = {"e051": e051.make_fit_predict(helper), "e053": e053.make_fit_predict(helper)}

    rows = []
    for seed in SEEDS:
        for name, fp in models.items():
            oof, folds = np.zeros(len(y)), []
            for tr, va in splits:
                p_va, _ = fp(X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va], Xt, seed)
                oof[va] = p_va
                folds.append(roc_auc_score(y.iloc[va], p_va))
            rows.append({"seed": seed, "model": name, "cv": roc_auc_score(y, oof), **{f"f{k}": a for k, a in enumerate(folds)}})
            print(f"seed {seed} {name}: CV {rows[-1]['cv']:.5f}  folds {np.round(folds, 5)}", flush=True)

    df = pd.DataFrame(rows)
    gap = df[df.model == "e053"].set_index("seed").drop(columns="model") - df[df.model == "e051"].set_index("seed").drop(columns="model")
    print("\ne053 - e051 per seed (pooled CV and per fold):")
    print(gap.round(5).to_string())
    wins = int((gap.drop(columns="cv").to_numpy() > 0).sum())
    print(f"\nmean gap {gap.cv.mean():+.5f}, seed-folds won {wins}/{gap.drop(columns='cv').size}, "
          f"seed-to-seed std of a single model's CV: e051 {df[df.model == 'e051'].cv.std():.5f}, "
          f"e053 {df[df.model == 'e053'].cv.std():.5f}")
