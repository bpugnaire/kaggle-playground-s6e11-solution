"""Ensemble check: what does each model add on top of the others?

Stacker = logistic regression on the models' OOF predictions in log-odds space, fitted on 4 folds
and scored on the 5th (so the blend weights never see the rows they're scored on).
Forward selection: start from the best single model, then repeatedly add the model that raises
the stacked CV most; stop when nothing adds >= MIN_GAIN.

Run: uv run python -m eda.05_ensemble_check [exp ...]   (default: all finished experiments)
"""

import json
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.cv import ARTIFACTS
from common.data import load_data

MIN_GAIN = 0.00002


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def stack_cv(Z, y, splits):
    s, folds, coefs = np.zeros(len(y)), [], []
    for tr, va in splits:
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(Z[tr], y[tr])
        s[va] = lr.decision_function(Z[va])
        folds.append(roc_auc_score(y[va], s[va]))
        coefs.append(lr.coef_[0])
    return roc_auc_score(y, s), np.array(folds), np.mean(coefs, axis=0)


if __name__ == "__main__":
    train, _, splits = load_data()
    y = train["is_fraud"].to_numpy()
    names = sys.argv[1:] or sorted(d.name for d in ARTIFACTS.glob("e*") if (d / "oof_preds.npy").exists())
    O = {n: logit(np.load(ARTIFACTS / n / "oof_preds.npy")) for n in names}
    cv = {n: json.loads((ARTIFACTS / n / "meta.json").read_text())["cv_auc_pooled"] for n in names}

    chosen = [max(names, key=cv.get)]
    best, best_f, _ = stack_cv(O[chosen[0]][:, None], y, splits)
    print(f"start: {chosen[0]}  CV {best:.5f}")
    while True:
        trials = {}
        for n in names:
            if n not in chosen:
                trials[n] = stack_cv(np.column_stack([O[m] for m in chosen + [n]]), y, splits)
        if not trials:
            break
        n, (score, folds, _) = max(trials.items(), key=lambda kv: kv[1][0])
        if score - best < MIN_GAIN:
            print(f"stop: best next candidate {n} adds only {score - best:+.5f}")
            break
        rho = spearmanr(O[n], np.column_stack([O[m] for m in chosen]).mean(1))[0]
        print(f"+ {n:28s} CV {score:.5f} ({score - best:+.5f}, better on {(folds > best_f).sum()}/5 folds, "
              f"rank-corr with current set {rho:.3f})")
        chosen.append(n)
        best, best_f = score, folds

    _, folds, coefs = stack_cv(np.column_stack([O[m] for m in chosen]), y, splits)
    print(f"\nfinal stack: CV {best:.5f}, folds {np.round(folds, 5)}")
    for m, c in zip(chosen, coefs):
        print(f"  {m:28s} single CV {cv[m]:.5f}  weight {c:+.3f}")
