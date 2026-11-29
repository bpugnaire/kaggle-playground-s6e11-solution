"""Full-data refit: test predictions from ONE more fit of a member on ALL training rows.

    uv run python -m common.refit e051_xgb_glm_boost_fixed e035_catboost_tok_features ...

Our usual test predictions average the 5 fold models, each trained on 80% of the rows. A refit repeats the
member's exact recipe (target encodings included, so every value's fraud rate now comes from 100% of the
rows) on all 700k rows and predicts the test set once. Public S6E11 notebooks measured LB +0.0002 from this.
Many values occur in only a few rows, so encodings from all rows are noticeably less noisy.

CV can't measure it (no row is left out), so the member's OOF/CV stays the fold one; only test changes.
Same settings as the fold models (same tree counts: conservative with 25% more rows).
Writes artifacts/<member>/test_preds_refit.npy (+ refit.json); `make_ensemble --refit` uses those files.
"""

import json
import sys
import time

import numpy as np
from scipy.stats import spearmanr

from common.cv import ARTIFACTS
from common.feature_sets import TE_COLS, load_e017_features
from common.models import make_gbdt_te_fit_predict, make_xgb_te_fit_predict


def _registry():
    """member -> function(helper) returning that member's fit_predict (all use e017's features)."""
    from experiments import (e022_xgb_tok_downsample_bag as e022, e033_logreg_tok_tunedC as e033,
                             e034_gam_tok_features as e034, e035_catboost_tok_features as e035,
                             e036_lgbm_tok_features as e036, e037_logreg_sparse_onehot as e037,
                             e042_xgb_pseudo_labels as e042, e043_xgb_tuned_shallow as e043,
                             e051_xgb_glm_boost_fixed as e051, e052_xgb_glm_boost_bag5 as e052)
    return {
        "e022_xgb_tok_downsample_bag": e022.make_fit_predict,
        "e033_logreg_tok_tunedC": e033.make_fit_predict,
        "e034_gam_tok_features": e034.make_fit_predict,
        "e035_catboost_tok_features": lambda h: make_gbdt_te_fit_predict(e035.make_model, TE_COLS + h, h),
        "e036_lgbm_tok_features": lambda h: make_gbdt_te_fit_predict(e036.make_model, TE_COLS + h, h),
        "e037_logreg_sparse_onehot": e037.make_fit_predict,
        "e042_xgb_pseudo_labels": e042.make_fit_predict,
        "e043_xgb_tuned_shallow": lambda h: make_xgb_te_fit_predict(e043.PARAMS, TE_COLS + h, h),
        "e051_xgb_glm_boost_fixed": e051.make_fit_predict,
        "e052_xgb_glm_boost_bag5": e052.make_fit_predict,
    }


def _own_features_registry():
    """member -> function() returning (X, y, X_test, fit_predict) for members with their own feature sets."""
    from experiments import (e062_glm_pooled_tokens as e062, e063_lgbm_pooled_tokens as e063,
                             e064_glm_boost_v2 as e064, e066_glm_soft_pseudo_te as e066)

    def e062_():
        X, y, X_test, _, raw, keys, groups = e062.load_features()
        return X, y, X_test, e062.make_fit_predict(raw, keys, groups)

    def e063_():
        X, y, X_test, _, keys, helper, groups = e063.load_features()
        return X, y, X_test, e063.make_fit_predict(keys, helper, groups)

    def e064_():
        X, y, X_test, _, raw, glm_keys, tree_keys, drop, groups = e064.load_features()
        return X, y, X_test, e064.make_fit_predict(raw, glm_keys, tree_keys, drop, groups)

    def e066_():  # 2 passes: pass-1 GLM on all rows gives the test rows' soft labels, then the final GLM
        X, y, X_test, _, raw, keys, groups = e062.load_features()
        return X, y, X_test, e066.make_fit_predict(raw, keys, groups)

    return {"e062_glm_pooled_tokens": e062_, "e063_lgbm_pooled_tokens": e063_, "e064_glm_boost_v2": e064_,
            "e066_glm_soft_pseudo_te": e066_}


def main(members):
    reg, own = _registry(), _own_features_registry()
    unknown = [m for m in members if m not in reg and m not in own]
    if unknown:
        sys.exit(f"no refit recipe for {unknown}; known: {sorted(reg) + sorted(own)}")
    if any(m in reg for m in members):
        X17, y17, X_test17, _, helper = load_e017_features()
    for m in members:
        t0 = time.time()
        if m in own:
            X, y, X_test, fp = own[m]()
        else:
            X, y, X_test, fp = X17, y17, X_test17, reg[m](helper)
        # fit_predict needs a "valid" set: give it a few training rows and ignore that output
        _, p_te = fp(X, y, X.iloc[:1000], y.iloc[:1000], X_test, 42)
        p_te = np.asarray(p_te)
        fold_avg = np.load(ARTIFACTS / m / "test_preds.npy")
        rc = float(spearmanr(p_te, fold_avg)[0])
        np.save(ARTIFACTS / m / "test_preds_refit.npy", p_te)
        (ARTIFACTS / m / "refit.json").write_text(json.dumps(
            {"rows": len(X), "seconds": round(time.time() - t0), "rank_corr_with_fold_average": round(rc, 5),
             "test_mean_refit": float(p_te.mean()), "test_mean_fold_average": float(fold_avg.mean())}, indent=2))
        print(f"{m}: refit in {time.time() - t0:.0f}s | rank-corr with fold-average test preds {rc:.4f} | "
              f"mean {p_te.mean():.4f} vs {fold_avg.mean():.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
