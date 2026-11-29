"""Build a stacked ensemble from finished experiments and save it like an experiment.

    uv run python -m common.make_ensemble s001_stack e014_xgb_parts_lr02 e015_gam_te5_parts e011_xgb_te5_count
    uv run python -m common.make_ensemble --nonneg s004_stack e043... e035...     (weights forced >= 0)
    add --refit to use each member's test_preds_refit.npy (common/refit.py) when it exists

Stacker = logistic regression on the members' predictions in log-odds space.
- OOF / CV: fitted on 4 folds, scored on the 5th (same as eda/05_ensemble_check.py), so the
  reported CV is honest.
- Test: one stacker fitted on ALL OOF rows, applied to the members' test predictions.
Writes artifacts/<name>/{oof_preds,test_preds}.npy + meta.json, so common.make_submission works.
"""

import json
import sys
from datetime import datetime, timezone

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.cv import ARTIFACTS
from common.data import load_data


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


class NonNegLR:
    """Logistic regression on logits with every weight >= 0 (intercept free), no penalty.
    eda/10: as good as the plain stacker fold-honestly, and a negative weight on a member that ranks
    rows like the others is usually the stacker fitting noise."""

    def fit(self, Z, y):
        k = Z.shape[1]

        def loss(w):
            s = Z @ w[:k] + w[k]
            g = 1 / (1 + np.exp(-s)) - y
            return np.mean(np.logaddexp(0, s) - y * s), np.append(Z.T @ g, g.sum()) / len(y)

        r = minimize(loss, np.append(np.full(k, 1.0 / k), -4.0), jac=True, method="L-BFGS-B",
                     bounds=[(0, None)] * k + [(None, None)])
        self.coef_, self.intercept_ = r.x[None, :k], r.x[k:]
        return self

    def predict_proba(self, Z):
        p = 1 / (1 + np.exp(-(Z @ self.coef_[0] + self.intercept_[0])))
        return np.column_stack([1 - p, p])


def main(name, members, nonneg=False, refit=False):
    make = NonNegLR if nonneg else (lambda: LogisticRegression(C=1.0, max_iter=2000))
    out = ARTIFACTS / name
    if (out / "meta.json").exists():
        sys.exit(f"{out} already exists; pick a new name")
    for m in members:  # e.g. a model whose license forbids using its outputs as features of another model
        meta_m = ARTIFACTS / m / "meta.json"
        if meta_m.exists() and json.loads(meta_m.read_text()).get("no_stack"):
            sys.exit(f"{m} is marked no_stack ({json.loads(meta_m.read_text()).get('license_note')}); not stacking it")
    train, _, splits = load_data()
    y = train["is_fraud"].to_numpy()
    Z = np.column_stack([logit(np.load(ARTIFACTS / m / "oof_preds.npy")) for m in members])
    def test_file(m):
        f = ARTIFACTS / m / "test_preds_refit.npy"
        return f if refit and f.exists() else ARTIFACTS / m / "test_preds.npy"

    Zt = np.column_stack([logit(np.load(test_file(m))) for m in members])
    test_sources = {m: test_file(m).name for m in members}

    oof, folds = np.zeros(len(y)), []
    for tr, va in splits:
        lr = make().fit(Z[tr], y[tr])
        oof[va] = lr.predict_proba(Z[va])[:, 1]
        folds.append(roc_auc_score(y[va], oof[va]))
    final = make().fit(Z, y)
    test = final.predict_proba(Zt)[:, 1]

    out.mkdir(parents=True)
    np.save(out / "oof_preds.npy", oof)
    np.save(out / "test_preds.npy", test)
    meta = {"exp_id": name, "kind": "stack", "members": members, "stacker": "non-negative LR on logits" if nonneg else "LogisticRegression(C=1) on logits",
            "weights": dict(zip(members, final.coef_[0].round(4).tolist())), "cv_auc_pooled": roc_auc_score(y, oof),
            "fold_aucs": folds, "test_sources": test_sources, "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{name}: CV {meta['cv_auc_pooled']:.5f} folds {np.round(folds, 5)} weights {meta['weights']}")
    # sanity check: test predictions should rank like the members' test predictions
    print("test rank-corr with each member:", {m: round(float(np.corrcoef(np.argsort(np.argsort(test)), np.argsort(np.argsort(Zt[:, i])))[0, 1]), 4) for i, m in enumerate(members)})


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("--nonneg", "--refit")]
    main(args[0], args[1:], nonneg="--nonneg" in sys.argv, refit="--refit" in sys.argv)
