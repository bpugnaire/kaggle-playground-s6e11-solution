"""How honest is our stack CV, and is the LB shortfall just noise?

1. Nested stack selection. We picked s013 among several stack configurations (s006-s014) on the same OOF rows,
   which makes its CV a bit optimistic. Here, for each outer fold k, the configuration is chosen using ONLY the
   other 4 folds (its fold-honest inner CV there), refitted on those 4 folds, and scored on fold k. The pooled AUC
   of these held-out scores is an honest CV of "build several stacks, keep the best".
2. LB-noise bootstrap. The public LB is ~20% of test (~60k rows). On random 60k-row subsets of the OOF predictions,
   how big is the s013 - s005 AUC gain, and how often is it <= +0.00016 (what the public LB showed)?

Run: uv run python -m eda.15_stack_honesty
"""

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from common.cv import ARTIFACTS
from common.data import load_data
from common.make_ensemble import NonNegLR, logit

CONFIGS = [f"s{n:03d}_stack" for n in range(6, 15)]


def stack_oof(Z, y, folds_idx):
    """Fold-honest OOF of a non-negative LR stack over the given folds (fit on the others, score each)."""
    out = np.zeros(len(y))
    for k, va in enumerate(folds_idx):
        tr = np.concatenate([f for j, f in enumerate(folds_idx) if j != k])
        out[va] = NonNegLR().fit(Z[tr], y[tr]).predict_proba(Z[va])[:, 1]
    return out


if __name__ == "__main__":
    train, _, splits = load_data()
    y = train["is_fraud"].to_numpy()
    members = {c: json.load(open(ARTIFACTS / c / "meta.json"))["members"] for c in CONFIGS}
    cache = {}

    def Z(cfg):
        return np.column_stack([cache.setdefault(m, logit(np.load(ARTIFACTS / m / "oof_preds.npy")))
                                for m in members[cfg]])

    vas = [va for _, va in splits]
    nested, picks = np.zeros(len(y)), []
    for k, va in enumerate(vas):
        inner = [f for j, f in enumerate(vas) if j != k]
        rows = np.concatenate(inner)
        scores = {}
        for cfg in CONFIGS:
            o = stack_oof(Z(cfg), y, inner)
            scores[cfg] = roc_auc_score(y[rows], o[rows])
        best = max(scores, key=scores.get)
        picks.append(best)
        Zb = Z(best)
        nested[va] = NonNegLR().fit(Zb[rows], y[rows]).predict_proba(Zb[va])[:, 1]
        print(f"outer fold {k}: picked {best} (inner CV {scores[best]:.5f}); "
              f"held-out AUC {roc_auc_score(y[va], nested[va]):.5f}", flush=True)
    s013 = np.load(ARTIFACTS / "s013_stack" / "oof_preds.npy")
    s005 = np.load(ARTIFACTS / "s005_stack" / "oof_preds.npy")
    print(f"\nnested CV (choose the stack inside the 4 training folds): {roc_auc_score(y, nested):.5f}  "
          f"vs s013 as reported {roc_auc_score(y, s013):.5f}  -> selection optimism "
          f"{(roc_auc_score(y, s013) - roc_auc_score(y, nested)) * 1e5:+.1f}e-5")

    rng = np.random.default_rng(0)
    full = roc_auc_score(y, s013) - roc_auc_score(y, s005)
    d = []
    for _ in range(1000):
        i = rng.choice(len(y), 60_000, replace=False)
        d.append(roc_auc_score(y[i], s013[i]) - roc_auc_score(y[i], s005[i]))
    d = np.array(d)
    print(f"\ns013 - s005 on all OOF rows: {full * 1e5:+.1f}e-5; on random 60k-row subsets: mean {d.mean() * 1e5:+.1f}e-5, "
          f"std {d.std() * 1e5:.1f}e-5, 5-95% [{np.quantile(d, 0.05) * 1e5:+.1f}, {np.quantile(d, 0.95) * 1e5:+.1f}]e-5; "
          f"P(gain <= +16e-5) = {(d <= 0.00016).mean():.3f}")
