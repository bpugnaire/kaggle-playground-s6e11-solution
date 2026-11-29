"""GLM screen: which design changes lift a plain logistic regression (no trees) towards the GLM boost?

For each outer fold, every candidate key is target-encoded once (inside the fold, as in the experiments) and cached
in $S6E11_CACHE (default: eda/outputs/cache_glm, git-ignored by *.npz? no: keep it out of git). Then many GLM designs
are fitted on the same encodings and scored on the fold. Nothing is saved as an experiment: winners get a numbered
experiment run through run_cv.

Baseline "base" = e031's design: standardised raw numbers + one-hot of low-cardinality columns + standardised
logit(TE) of e031's keys (5 TE columns, int/dec parts, GPT-2 tokens), LogisticRegression(C=1).

Run: uv run python -m eda.12_glm_screen [variant ...]
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from common.feature_sets import TE_COLS
from common.features import add_target_encoding
from experiments.e054_xgb_glm_boost_counts import load_features as load_e054
from experiments.e055_xgb_glm_boost_allkeys import load_features as load_e055
from experiments.e056_xgb_glm_boost_pairs_glm import pair_keys

CODES = {}  # raw column -> integer code (floats as deciles), filled by load()
CACHE = Path(os.environ.get("S6E11_CACHE", Path(__file__).parent / "outputs" / "cache_glm"))
SMOOTHINGS = (20,)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load(with_all_pairs=True):
    """with_all_pairs=False skips the 276 pair keys and their counts (~2.5 GB in memory)."""
    X, y, X_test, splits, base_helper, _ = load_e054()
    base_keys = TE_COLS + base_helper
    X, y, X_test, splits, te_all, helper_all, cnt_all = load_e055()
    p_tr, _ = pair_keys(X, X_test)
    X = pd.concat([X, p_tr], axis=1)
    pairs = list(p_tr.columns)
    raw = [c for c in X.columns if c not in helper_all and not c.startswith("cnt_") and c not in pairs]
    digit = [c for c in te_all if c not in base_keys and c not in raw]
    keys = {"base": base_keys, "raw_all": [c for c in raw if c not in base_keys], "digit": digit, "pairs": pairs}
    # every pair of the 24 raw columns (floats with > 25 values as deciles), label-free
    code = {}
    for c in raw:
        s = X[c]
        if str(s.dtype) != "category" and s.nunique() > 25:
            code[c] = pd.qcut(s, 10, labels=False, duplicates="drop").to_numpy()
        else:
            code[c] = pd.factorize(s.astype(str))[0]
    allp = {}
    for i, a in enumerate(raw):
        for b in raw[i + 1:]:
            if with_all_pairs:
                allp[f"ap_{a}__{b}"] = pd.factorize(code[a] * 1000 + code[b])[0].astype(np.int32)
    X = pd.concat([X, pd.DataFrame(allp, index=X.index)], axis=1)
    keys["pairs_all"] = list(allp)
    CODES.update(code)
    for k in pairs + keys["pairs_all"]:  # counts of the pair keys (train only is enough here: label-free)
        X[f"cnt_{k}"] = X[k].map(X[k].value_counts()).to_numpy(np.float32)
    return X, y, splits, raw, keys


def encodings(X, y, splits, all_keys, smoothing, tag="", seed=0):
    """Per fold: path of an npz with tr/va arrays of TE of all_keys (computed once, cached on disk).
    `seed` = the inner-fold split for the training rows' encodings (valid rows don't depend on it)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = tag + (f"_seed{seed}" if seed else "")
    out = []
    for f, (tr, va) in enumerate(splits):
        path = CACHE / f"fold{f}{tag}_s{smoothing}.npz"
        if path.exists() and list(np.load(path)["keys"]) == all_keys:
            out.append(path)
            continue
        t = time.time()
        a, b, _ = add_target_encoding(X.iloc[tr][all_keys], y.iloc[tr], X.iloc[va][all_keys], X.iloc[va][all_keys][:1],
                                      all_keys, smoothing=smoothing, seed=seed)
        cols = [f"te_{k}" for k in all_keys]
        e = {"tr": a[cols].to_numpy(np.float32), "va": b[cols].to_numpy(np.float32)}
        np.savez(path, keys=np.array(all_keys), **e)
        print(f"  encoded fold {f} {tag} (smoothing {smoothing}) in {time.time() - t:.0f}s", flush=True)
        out.append(path)
    return out


# ---------------------------------------------------------------- designs
def raw_block(Xtr, Xva, raw):
    one = [c for c in raw if str(Xtr[c].dtype) == "category" or Xtr[c].nunique() <= 25]
    lin = [c for c in raw if c not in one]
    sc = StandardScaler().fit(Xtr[lin].to_numpy(float))
    oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(Xtr[one].astype(str))
    return [np.hstack([sc.transform(Xtr[lin].to_numpy(float)), oh.transform(Xtr[one].astype(str))]),
            np.hstack([sc.transform(Xva[lin].to_numpy(float)), oh.transform(Xva[one].astype(str))])]


def std(a, b):
    sc = StandardScaler().fit(a)
    return sc.transform(a), sc.transform(b)


def design(v, Xtr, Xva, E, idx, raw, keys):
    """Returns (train matrix, valid matrix) for variant v."""
    sets = ["base"] + [s for s in ("raw_all", "digit", "pairs", "pairs_all") if s in v["sets"]]
    ks = [k for s in sets for k in keys[s]]
    cols = [idx[k] for k in ks]
    Ltr, Lva = logit(E["tr"][:, cols]), logit(E["va"][:, cols])
    blocks_tr, blocks_va = raw_block(Xtr, Xva, raw)
    blocks_tr, blocks_va = [blocks_tr], [blocks_va]
    a, b = std(Ltr, Lva)
    blocks_tr.append(a); blocks_va.append(b)
    for extra in v.get("extra_smooth", []):  # the same keys encoded with another smoothing weight
        Etr, Eva = extra["tr"][:, cols], extra["va"][:, cols]
        a, b = std(logit(Etr), logit(Eva))
        blocks_tr.append(a); blocks_va.append(b)
    if v.get("rel") or v.get("bins"):
        Ctr = np.log1p(Xtr[[f"cnt_{k}" for k in ks]].to_numpy(float))
        Cva = np.log1p(Xva[[f"cnt_{k}" for k in ks]].to_numpy(float))
    if v.get("bins"):  # logit(TE) x 1[count in quartile q]: one trust weight per count quartile and key
        qs = np.quantile(Ctr, [0.25, 0.5, 0.75], axis=0)
        btr = (Ctr[:, :, None] > qs.T[None]).sum(2)
        bva = (Cva[:, :, None] > qs.T[None]).sum(2)
        for q in range(4):
            a, b = std(Ltr * (btr == q), Lva * (bva == q))
            blocks_tr.append(a); blocks_va.append(b)
    if v.get("rel"):  # logit(TE) x log(count): the GLM learns how much to trust an encoding given its support
        mu, sd = Ctr.mean(0), Ctr.std(0) + 1e-9
        a, b = std(Ltr * (Ctr - mu) / sd, Lva * (Cva - mu) / sd)
        blocks_tr.append(a); blocks_va.append(b)
        if v.get("logcnt"):
            a, b = std(Ctr, Cva)
            blocks_tr.append(a); blocks_va.append(b)
    if v.get("spline"):  # a curved correction per encoding
        st = SplineTransformer(n_knots=v["spline"], degree=3, include_bias=False).fit(Ltr)
        a, b = std(st.transform(Ltr), st.transform(Lva))
        blocks_tr.append(a); blocks_va.append(b)
    return np.hstack(blocks_tr).astype(np.float64), np.hstack(blocks_va).astype(np.float64)


VARIANTS = {
    "base": {"sets": []},
    "pairs": {"sets": ["pairs"]},
    "raw_all": {"sets": ["raw_all"]},
    "digit": {"sets": ["digit"]},
    "rel": {"sets": [], "rel": True},
    "rel_logcnt": {"sets": [], "rel": True, "logcnt": True},
    "spline5": {"sets": [], "spline": 5},
    "rel_spline5": {"sets": [], "rel": True, "spline": 5},
    "rel_pairs": {"sets": ["pairs"], "rel": True},
    "rel_pairs_digit": {"sets": ["pairs", "digit"], "rel": True},
    "base_C0.1": {"sets": [], "C": 0.1},
    "rel_C0.1": {"sets": [], "rel": True, "C": 0.1},
    "rel_pairs_all": {"sets": ["pairs", "pairs_all"], "rel": True},
    "pairs_all": {"sets": ["pairs", "pairs_all"]},
    "rel_pairs_all_C0.1": {"sets": ["pairs", "pairs_all"], "rel": True, "C": 0.1},
    "rel_pairs_bins": {"sets": ["pairs"], "rel": True, "bins": True},
    "rel_pairs_seed5": {"sets": ["pairs"], "rel": True, "seeds": 5},
    "rel_pairs_smooth": {"sets": ["pairs"], "rel": True, "smooth": [5, 100]},
    "rel_pairs_smooth6": {"sets": ["pairs"], "rel": True, "smooth": [2, 5, 50, 100, 300, 1000]},
    "rel_pairs_smooth_digit": {"sets": ["pairs", "digit"], "rel": True, "smooth": [5, 100]},
    "rel_pairs_smooth_seed5": {"sets": ["pairs"], "rel": True, "smooth": [5, 100], "seeds": 5},
    "rel_foldpairs13": {"sets": ["pairs"], "rel": True, "fold_pairs": 13},
    "rel_foldpairs25": {"sets": ["pairs"], "rel": True, "fold_pairs": 25},
}


def select_pairs(X, y, tr, pair_keys, k=13):
    """In-fold pair selection (training rows only): G-test of each pair's cells against the additive guess built
    from the two columns' own fraud rates (megayak's test). Returns the k pairs with the largest z = (G - df) / sqrt(2 df)."""
    yt = y.iloc[tr].to_numpy(float)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    prior, z = yt.mean(), {}
    for name in pair_keys:
        a, b = name[3:].split("__")
        ua, ub = CODES[a][tr], CODES[b][tr]
        ra = np.bincount(ua, weights=yt) / np.maximum(np.bincount(ua), 1)
        rb = np.bincount(ub, weights=yt) / np.maximum(np.bincount(ub), 1)
        add = lg(ra)[ua] + lg(rb)[ub] - lg(prior)
        kc = pd.factorize(X[name].to_numpy()[tr])[0]
        s, n = np.bincount(kc, weights=yt), np.bincount(kc)
        r = np.bincount(kc, weights=1 / (1 + np.exp(-add))) / n
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(s > 0, s * np.log(s / (n * r)), 0) + np.where(n > s, (n - s) * np.log((n - s) / (n * (1 - r))), 0)
        df = max((n > 0).sum() - 1 - (len(ra) - 1) - (len(rb) - 1), 1)
        z[name] = (2 * np.nansum(g) - df) / np.sqrt(2 * df)
    return sorted(z, key=z.get, reverse=True)[:k]


def fold_encodings(f, need_all_pairs):
    z = np.load(E_MAIN[f])
    if not need_all_pairs:
        return {"tr": z["tr"], "va": z["va"]}
    p = np.load(E_PAIRS[f])
    return {"tr": np.hstack([z["tr"], p["tr"]]), "va": np.hstack([z["va"], p["va"]])}


if __name__ == "__main__":
    names = sys.argv[1:] or list(VARIANTS)
    X, y, splits, raw, keys = load()
    main_keys = [k for s in ("base", "raw_all", "digit", "pairs") for k in keys[s]]
    idx = {k: i for i, k in enumerate(main_keys + keys["pairs_all"])}
    print({s: len(k) for s, k in keys.items()}, flush=True)
    E_MAIN = encodings(X, y, splits, main_keys, 20)
    if any("pairs_all" in VARIANTS[n]["sets"] or VARIANTS[n].get("fold_pairs") for n in names):
        E_PAIRS = encodings(X, y, splits, keys["pairs_all"], 20, tag="_allpairs")
    res = {}
    for name in ["base"] + [n for n in names if n != "base"]:
        v, t, folds, oof = VARIANTS[name], time.time(), [], np.zeros(len(y))
        seed_paths = [encodings(X, y, splits, main_keys, 20, seed=s) for s in range(1, v.get("seeds", 1))]
        smooth_paths = [encodings(X, y, splits, main_keys, m) for m in v.get("smooth", [])]
        for f, (tr, va) in enumerate(splits):
            v_f = {**v, "extra_smooth": [np.load(p[f]) for p in smooth_paths]}
            keys_f = keys
            if v.get("fold_pairs"):  # pairs chosen on this fold's training rows instead of megayak's list
                keys_f = {**keys, "pairs": select_pairs(X, y, tr, keys["pairs_all"], v["fold_pairs"])}
                print(f"  fold {f} pairs: {[p[3:] for p in keys_f['pairs']]}", flush=True)
            need_all = "pairs_all" in v["sets"] or bool(v.get("fold_pairs"))
            runs = [fold_encodings(f, need_all)] + [np.load(p[f]) for p in seed_paths]
            for E in runs:  # several runs = GLMs on differently seeded training encodings, logits averaged
                A, B = design(v_f, X.iloc[tr], X.iloc[va], E, idx, raw, keys_f)
                m = LogisticRegression(C=v.get("C", 1.0), max_iter=500, tol=1e-6, solver="newton-cholesky").fit(A, y.iloc[tr])
                oof[va] += m.decision_function(B) / len(runs)
            folds.append(roc_auc_score(y.iloc[va], oof[va]))
        res[name] = (roc_auc_score(y, oof), np.array(folds))
        d = (res[name][1] - res["base"][1]) * 1e5
        print(f"{name:18s} CV {res[name][0]:.5f}  vs base {(res[name][0] - res['base'][0]) * 1e5:+6.1f}e-5  "
              f"folds {np.round(d).astype(int)}  ({A.shape[1]} inputs, {time.time() - t:.0f}s)", flush=True)
