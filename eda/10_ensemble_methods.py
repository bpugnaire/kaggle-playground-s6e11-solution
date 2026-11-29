"""EDA 10 - which way of combining our models works best? Every method is scored fold-honestly:
for each of the 5 shared folds, the method (weights AND member selection) is fitted on the other
4 folds' OOF predictions only, then scores the held-out fold. So a method that "selects the lucky
members" pays for it here, unlike in eda/05 where the selection saw all folds.

Pool = boosted trees, GLMs (GAM), logistic regressions, RealMLP, foundation models (TabPFN, TabICL).
Inputs are each member's OOF logit, standardised (mean 0, sd 1) for the averaging methods, because
e.g. downsampled bags shift/scale logits differently from a calibrated logistic regression.

Methods
  single      best single member (chosen on the training folds)
  mean_fam    equal-weight mean of one member per family (fixed list, no fitting)
  rank_fam    same, averaging ranks instead of logits
  lr_all      logistic regression stacker on all pool logits (C=1)
  nnlr_all    same with weights forced >= 0 (a negative weight usually means overfitting the noise)
  lr_fwd      logistic regression stacker + greedy forward selection, selection done INSIDE the 4
              training folds (leave-one-fold-out among them)
  hill        Caruana hill climbing: repeatedly add (with replacement) the member that most improves
              the training folds' AUC of the mean; weights = how often each was picked
  lgbm        small LightGBM stacker on the pool logits (can learn non-linear combinations)

Run: uv run python -m eda.10_ensemble_methods | tee eda/outputs/10_ensemble_methods.txt
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.cv import ARTIFACTS
from common.data import TARGET, load_data

POOL = ["e043_xgb_tuned_shallow", "e022_xgb_tok_downsample_bag", "e042_xgb_pseudo_labels", "e036_lgbm_tok_features",
        "e035_catboost_tok_features", "e033_logreg_tok_tunedC", "e037_logreg_sparse_onehot", "e034_gam_tok_features",
        "e015_gam_te5_parts", "e028_realmlp_tok_32ep", "e026_realmlp_tok_features", "e003_tabpfn_baseline",
        "e002_tabicl_baseline", "e012_xgb_te5_parts"]
POOL += [m for m in sys.argv[1:] if m not in POOL]  # e.g. e047 / CatBoost GPU runs when they exist
FAMILY = ["e043_xgb_tuned_shallow", "e035_catboost_tok_features", "e033_logreg_tok_tunedC", "e034_gam_tok_features",
          "e028_realmlp_tok_32ep", "e003_tabpfn_baseline"]

train, _, splits = load_data()
y = train[TARGET].to_numpy()


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


Z = np.column_stack([logit(np.load(ARTIFACTS / m / "oof_preds.npy")) for m in POOL])
Zs = (Z - Z.mean(0)) / Z.std(0)
col = {m: i for i, m in enumerate(POOL)}
auc = roc_auc_score


def fit_lr(Ztr, ytr, C=1.0):
    return LogisticRegression(C=C, max_iter=2000).fit(Ztr, ytr)


def fit_nnlr(Ztr, ytr):
    """Logistic regression with weights >= 0 (intercept free), by L-BFGS-B on the log-loss."""
    k = Ztr.shape[1]

    def loss(w):
        s = Ztr @ w[:k] + w[k]
        p = 1 / (1 + np.exp(-s))
        g = p - ytr
        return np.mean(np.logaddexp(0, s) - ytr * s), np.append(Ztr.T @ g, g.sum()) / len(ytr)

    w0 = np.append(np.full(k, 1.0 / k), -4.0)
    r = minimize(loss, w0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * k + [(None, None)])
    return r.x


def lr_forward(Ztr, ytr, fold_ids, max_k=8, min_gain=2e-5):
    """Greedy forward selection; each candidate set is scored by leave-one-fold-out among the training folds."""
    def score(cols):
        p = np.zeros(len(ytr))
        for f in np.unique(fold_ids):
            m = fold_ids == f
            p[m] = fit_lr(Ztr[~m][:, cols], ytr[~m]).decision_function(Ztr[m][:, cols])
        return auc(ytr, p)

    chosen, best = [], 0.0
    while len(chosen) < max_k:
        trials = {j: score(chosen + [j]) for j in range(Ztr.shape[1]) if j not in chosen}
        j, s = max(trials.items(), key=lambda kv: kv[1])
        if s - best < min_gain:
            break
        chosen, best = chosen + [j], s
    return chosen


def hill_climb(Ztr, ytr, n_iter=40):
    counts = np.zeros(Ztr.shape[1])
    total = np.zeros(len(ytr))
    best = -1
    for _ in range(n_iter):
        scores = [auc(ytr, total + Ztr[:, j]) for j in range(Ztr.shape[1])]
        j = int(np.argmax(scores))
        if scores[j] <= best + 1e-6:
            break
        best, total = scores[j], total + Ztr[:, j]
        counts[j] += 1
    return counts / counts.sum()


def fit_lgbm(Ztr, ytr):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=8, min_child_samples=300,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=8,
                              random_state=0).fit(Ztr, ytr)


fold_of = np.empty(len(y), dtype=int)
for k, (_, va) in enumerate(splits):
    fold_of[va] = k

methods = ["single", "mean_fam", "rank_fam", "lr_all", "nnlr_all", "lr_fwd", "hill", "lgbm"]
out = {m: np.zeros(len(y)) for m in methods}
picked = {m: [] for m in ["single", "lr_fwd", "hill", "nnlr_all"]}
for k, (tr, va) in enumerate(splits):
    ytr = y[tr]
    s_single = [auc(ytr, Z[tr, j]) for j in range(len(POOL))]
    j = int(np.argmax(s_single)); picked["single"].append(POOL[j])
    out["single"][va] = Z[va, j]
    fam = [col[m] for m in FAMILY]
    out["mean_fam"][va] = Zs[va][:, fam].mean(1)
    out["rank_fam"][va] = np.mean([rankdata(Z[va, c]) / len(va) for c in fam], axis=0)
    out["lr_all"][va] = fit_lr(Z[tr], ytr).decision_function(Z[va])
    w = fit_nnlr(Z[tr], ytr); out["nnlr_all"][va] = Z[va] @ w[:-1] + w[-1]
    picked["nnlr_all"].append({POOL[i]: round(float(w[i]), 2) for i in np.flatnonzero(w[:-1] > 0.01)})
    cols = lr_forward(Z[tr], ytr, fold_of[tr]); picked["lr_fwd"].append([POOL[c] for c in cols])
    out["lr_fwd"][va] = fit_lr(Z[tr][:, cols], ytr).decision_function(Z[va][:, cols])
    hw = hill_climb(Zs[tr], ytr); out["hill"][va] = Zs[va] @ hw
    picked["hill"].append({POOL[i]: round(float(hw[i]), 2) for i in np.flatnonzero(hw)})
    out["lgbm"][va] = fit_lgbm(Z[tr], ytr).predict_proba(Z[va])[:, 1]
    print(f"fold {k} done: " + " ".join(f"{m} {auc(y[va], out[m][va]):.5f}" for m in methods), flush=True)

print(f"\npool: {len(POOL)} members\n")
rows = []
for m in methods:
    fa = [auc(y[va], out[m][va]) for _, va in splits]
    rows.append((m, auc(y, out[m]), np.mean(fa), *fa))
T = pd.DataFrame(rows, columns=["method", "pooled", "fold_mean", "f0", "f1", "f2", "f3", "f4"])
ref = T.set_index("method").loc["lr_all", ["f0", "f1", "f2", "f3", "f4"]].to_numpy(float)
T["vs_lr_all"] = [np.mean(r[3:8] - ref) for r in T.itertuples(index=False, name=None)]
T["folds_better"] = [int(np.sum(np.array(r[3:8]) > ref)) for r in T.itertuples(index=False, name=None)]
print(T.sort_values("fold_mean", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
print("\nwhat each method picked per fold:")
for m, v in picked.items():
    print(f"  {m}:")
    for k, p in enumerate(v):
        print(f"    fold {k}: {json.dumps(p) if not isinstance(p, str) else p}")
