"""Seed check: is e014's CV lead over e012 bigger than what changing the random seed does?

Re-runs each experiment's own fit_predict on the shared folds with model seeds 1, 2, 3
(the target-encoding inner split stays fixed). Nothing is saved as an experiment.
Output: pooled CV per seed, and the e014 - e012 gap per seed and per fold.

Run: uv run python -m eda.06_seed_check
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.data import basic_features, load_data
from common.features import number_parts
from experiments import e012_xgb_te5_parts as e012
from experiments import e014_xgb_parts_lr02 as e014
from experiments.e013_xgb_parts_retuned import make_fit_predict

SEEDS = [1, 2, 3]

if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, X_test = basic_features(train, test)
    p_tr, p_te = number_parts(e012.PART_SOURCE_COLS)
    X, X_test = pd.concat([X, p_tr], axis=1), pd.concat([X_test, p_te], axis=1)
    Xt = X_test.iloc[:10]  # test predictions are not needed here
    models = {"e012": e012.fit_predict, "e014": make_fit_predict(e014.PARAMS)}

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
    gap = df[df.model == "e014"].set_index("seed").drop(columns="model") - df[df.model == "e012"].set_index("seed").drop(columns="model")
    print("\ne014 - e012 per seed (pooled CV and per fold):")
    print(gap.round(5).to_string())
    print(f"\nmean gap {gap.cv.mean():+.5f}, seed-to-seed std of a single model's CV: "
          f"e012 {df[df.model == 'e012'].cv.std():.5f}, e014 {df[df.model == 'e014'].cv.std():.5f}")
