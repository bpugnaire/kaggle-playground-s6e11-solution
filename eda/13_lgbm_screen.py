"""LightGBM screen: which feature sets lift a shallow LightGBM (4 leaves), and which features matter most?

Same idea as eda/12 (GLM screen), and it reuses its cached in-fold target encodings ($S6E11_CACHE). Every variant
is a shallow LightGBM with FIXED settings (no early stopping on the scored fold): 4 leaves, lr 0.03, 3000 trees,
colsample 0.5, subsample 0.8, min_child_samples 100 (the public GLM-boost tree settings). The AUC after
1000/2000/4000 trees is printed too, only to see whether 3000 is on the plateau.

Base = raw 24 columns (categoricals as LightGBM categories) + TE of e017's keys (5 columns, int/dec parts, GPT-2
tokens). Variants add one block at a time (counts, pairs, digit keys, ...), then combinations.

Feature analysis (--importance <variant>): LightGBM gain importance per fold, summed by feature TYPE and by SOURCE
column; (--drop <variant>): refit without one type at a time ("drop-group" importance = AUC lost).

Run: uv run python -m eda.13_lgbm_screen <variant> ...   |   --importance best_variant   |   --drop best_variant
"""

import importlib
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.feature_sets import TE_COLS

g = importlib.import_module("eda.12_glm_screen")

PARAMS = dict(n_estimators=4000, learning_rate=0.03, num_leaves=4, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255, verbose=-1, n_jobs=8)
N_MAIN, CHECKPOINTS = 3000, (1000, 2000, 3000, 4000)

VARIANTS = {
    "base": {"sets": []},
    "counts": {"sets": [], "counts": True},
    "pairs": {"sets": ["pairs"]},
    "pairs_all": {"sets": ["pairs", "pairs_all"]},
    "digit": {"sets": ["digit"]},
    "raw_all": {"sets": ["raw_all"]},
    "smooth": {"sets": [], "smooth": [5, 100]},
    "counts_pairs": {"sets": ["pairs"], "counts": True},
    "counts_pairs_smooth": {"sets": ["pairs"], "counts": True, "smooth": [5, 100]},
    "counts_pairs_digit": {"sets": ["pairs", "digit"], "counts": True},
    "counts_pairs_digit_rawall": {"sets": ["pairs", "digit", "raw_all"], "counts": True},
    # pair-free combinations (pairs hurt the trees: -0.0004 for 13, -0.0013 for 276)
    "counts_smooth": {"sets": [], "counts": True, "smooth": [5, 100]},
    "counts_digit": {"sets": ["digit"], "counts": True},
    "counts_rawall": {"sets": ["raw_all"], "counts": True},
    "counts_digit_rawall": {"sets": ["digit", "raw_all"], "counts": True},
    "counts_digit_smooth": {"sets": ["digit"], "counts": True, "smooth": [5, 100]},
}


def feature_type(c):
    """Group a column name into a feature type, for the importance tables."""
    if c.startswith("cnt_"):
        return "count of a key"
    if c.startswith("te5_") or c.startswith("te100_"):
        return "TE, other smoothing"
    if not c.startswith("te_"):
        return "raw column"
    k = c[3:]
    if k in TE_COLS:
        return "TE exact value (5 cols)"
    if k.startswith(("tok", "pre", "ntok")):
        return "TE GPT-2 token"
    if k.startswith("pair_"):
        return "TE pair (13)"
    if k.startswith("ap_"):
        return "TE pair (all 276)"
    if k.startswith(("int_", "dec_")) and k.split("_", 1)[1] in ("amount_usd", "account_balance_usd",
                                                                 "hours_since_last_txn", "distance_from_home_km"):
        return "TE int/dec part"
    if k.startswith(("ten_", "l1_", "l2_", "x10_", "d1_", "int_")):
        return "TE digit key"
    return "TE exact value (other cols)"


def source_columns(c, raw):
    """The raw column(s) a feature is built from."""
    name = c.split("_", 1)[1] if c.startswith(("te_", "cnt_", "te5_", "te100_")) else c
    for p in ("ap_", "pair_"):
        if name.startswith(p):
            return [r for r in raw if r in name[len(p):].split("__")]
    return [r for r in raw if name == r or name.endswith("_" + r)] or [name]


def matrix(v, Xs, E, extras, idx, keys, raw):
    sets = ["base"] + [s for s in ("raw_all", "digit", "pairs", "pairs_all") if s in v["sets"]]
    ks = [k for s in sets for k in keys[s]]
    cols = [idx[k] for k in ks]
    parts = [Xs[raw].reset_index(drop=True),
             pd.DataFrame(E[:, cols], columns=[f"te_{k}" for k in ks])]
    if v.get("counts"):
        parts.append(Xs[[f"cnt_{k}" for k in ks]].reset_index(drop=True).astype(np.float32))
    for m, Em in zip(v.get("smooth", []), extras):
        main = [idx[k] for k in ks if idx[k] < Em.shape[1]]
        parts.append(pd.DataFrame(Em[:, main], columns=[f"te{m}_{k}" for k in ks if idx[k] < Em.shape[1]]))
    return pd.concat(parts, axis=1)


def run(name, v, X, y, splits, idx, keys, raw, drop_type=None, importance=False):
    smooth_paths = [g.encodings(X, y, splits, g.MAIN_KEYS, m) for m in v.get("smooth", [])]
    oof = {n: np.zeros(len(y)) for n in CHECKPOINTS}
    imp, t = [], time.time()
    for f, (tr, va) in enumerate(splits):
        E = g.fold_encodings(f, "pairs_all" in v["sets"])
        ex_tr = [np.load(p[f])["tr"] for p in smooth_paths]
        ex_va = [np.load(p[f])["va"] for p in smooth_paths]
        A = matrix(v, X.iloc[tr], E["tr"], ex_tr, idx, keys, raw)
        B = matrix(v, X.iloc[va], E["va"], ex_va, idx, keys, raw)
        if drop_type:
            keep = [c for c in A.columns if feature_type(c) != drop_type]
            A, B = A[keep], B[keep]
        m = lgb.LGBMClassifier(**PARAMS, random_state=f).fit(A, y.iloc[tr])
        for n in CHECKPOINTS:
            oof[n][va] = m.predict(B, raw_score=True, num_iteration=n)
        if importance:
            imp.append(pd.Series(m.booster_.feature_importance("gain"), index=A.columns) /
                       m.booster_.feature_importance("gain").sum())
    folds = np.array([roc_auc_score(y.iloc[va], oof[N_MAIN][va]) for _, va in splits])
    curve = {n: roc_auc_score(y, oof[n]) for n in CHECKPOINTS}
    return roc_auc_score(y, oof[N_MAIN]), folds, curve, A.shape[1], time.time() - t, imp


def report(name, res, base):
    cv, folds, curve, n_in, secs, _ = res
    d = np.round((folds - base[1]) * 1e5).astype(int)
    print(f"{name:28s} CV {cv:.5f}  vs base {(cv - base[0]) * 1e5:+6.1f}e-5  folds {d}  "
          f"curve {' '.join(f'{n // 1000}k:{a:.5f}' for n, a in curve.items())}  ({n_in} inputs, {secs:.0f}s)", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = args.pop(0) if args and args[0].startswith("--") else None
    names = args if mode is None else args[:1]
    need_all = any("pairs_all" in VARIANTS[n]["sets"] for n in names)
    X, y, splits, raw, keys = g.load(with_all_pairs=need_all)  # the 276 pairs cost ~2.5 GB: only when needed
    g.MAIN_KEYS = [k for s in ("base", "raw_all", "digit", "pairs") for k in keys[s]]
    idx = {k: i for i, k in enumerate(g.MAIN_KEYS + keys["pairs_all"])}
    g.E_MAIN = g.encodings(X, y, splits, g.MAIN_KEYS, 20)
    if need_all:
        g.E_PAIRS = g.encodings(X, y, splits, keys["pairs_all"], 20, tag="_allpairs")
    base = run("base", VARIANTS["base"], X, y, splits, idx, keys, raw)
    report("base", base, base)

    if mode == "--importance":
        v = VARIANTS[args[0]]
        res = run(args[0], v, X, y, splits, idx, keys, raw, importance=True)
        report(args[0], res, base)
        imp = pd.concat(res[5], axis=1).mean(axis=1)
        print("\nShare of total gain by feature TYPE (mean over 5 folds):")
        print((imp.groupby(feature_type).sum().sort_values(ascending=False) * 100).round(1).to_string())
        print("\nShare of total gain by SOURCE column (a pair's gain is split between its two columns):")
        rows = []
        for c, w in imp.items():
            src = source_columns(c, raw)
            rows += [(s, w / len(src)) for s in src]
        print((pd.DataFrame(rows).groupby(0)[1].sum().sort_values(ascending=False) * 100).round(1).to_string())
        print("\nTop 25 single features:")
        print((imp.sort_values(ascending=False).head(25) * 100).round(2).to_string())
    elif mode == "--drop":
        v = VARIANTS[args[0]]
        full = run(args[0], v, X, y, splits, idx, keys, raw)
        report(args[0], full, base)
        A_cols = matrix(v, X.iloc[:5], g.fold_encodings(0, "pairs_all" in v["sets"])["va"][:5],
                        [], idx, keys, raw).columns
        for t in sorted({feature_type(c) for c in A_cols}):
            res = run(t, v, X, y, splits, idx, keys, raw, drop_type=t)
            print(f"  without {t:30s}: CV {res[0]:.5f}  lost {(full[0] - res[0]) * 1e5:+6.1f}e-5  "
                  f"folds {np.round((full[1] - res[1]) * 1e5).astype(int)}", flush=True)
    else:
        for name in args or [n for n in VARIANTS if n != "base"]:
            report(name, run(name, VARIANTS[name], X, y, splits, idx, keys, raw), base)
