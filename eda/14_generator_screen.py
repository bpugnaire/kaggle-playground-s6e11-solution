"""Generator-aware features screen: does the ORDER in which the generator wrote the columns carry signal, and do
token rates pooled across columns help?

If the rows were written left to right by a GPT-2-like model, each column was written right after the previous
one, so the tokens around a column boundary may carry information that no single-column key sees.
Blocks tested (each target-encoded inside the fold, inner folds for training rows; counts are label-free):
- bg_adj : key = last GPT-2 token of column j-1 + first token of column j, for the 23 adjacent CSV column pairs;
- bg_rand: the same construction for 23 random NON-adjacent column pairs (control: same kind and number of keys);
- pooled : the decimals / first decimal digit / integer's last token, with ONE fraud rate per code shared by the
           columns that write numbers the same way (4 two-decimal floats; velocity + risk score).
Models: the base GLM of eda/12 (e031 design, 0.95055) and the base shallow LightGBM of eda/13 (0.95071), each
with the block's encodings (+ counts) added. bg_adj beating bg_rand = evidence that generation order matters.

Run: uv run python -m eda.14_generator_screen [glm|lgbm] [variant ...]
"""

import importlib
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common.feature_sets import TE_COLS
from common.features import (CSV_ORDER, ORIG_ORDER, add_pooled_target_encoding, add_target_encoding,
                             cross_column_bigrams, pooled_keys, pooled_keys_extra, raw_tokens)
from experiments.e054_xgb_glm_boost_counts import load_features as load_e054

g12 = importlib.import_module("eda.12_glm_screen")
g13 = importlib.import_module("eda.13_lgbm_screen")
CACHE = g12.CACHE

ADJ = list(zip(CSV_ORDER[:-1], CSV_ORDER[1:]))
_rng = np.random.default_rng(0)
RAND = []
while len(RAND) < len(ADJ):
    i, j = sorted(_rng.choice(len(CSV_ORDER), 2, replace=False))
    if j - i > 1 and (CSV_ORDER[i], CSV_ORDER[j]) not in RAND:
        RAND.append((CSV_ORDER[i], CSV_ORDER[j]))

ADJ_ORIG = [p for p in zip(ORIG_ORDER[:-1], ORIG_ORDER[1:])]  # adjacent in the ORIGINAL dataset's column order

VARIANTS = {"base": [], "bg_adj": ["bg_adj"], "bg_rand": ["bg_rand"], "pooled": ["pooled"],
            "pooled_bg_adj": ["pooled", "bg_adj"],
            # round 2: the original column order, and more pooled groups
            "bg_orig": ["bg_orig"], "pooled_extra": ["pooled_extra"], "pooled_plus": ["pooled", "pooled_extra"]}


def load():
    X, y, X_test, splits, helper, _ = load_e054()
    n_tr, both, tokens = raw_tokens()
    all_pairs = list(dict.fromkeys(ADJ + RAND + ADJ_ORIG))
    bg = cross_column_bigrams(all_pairs, tokens)
    blocks = {"bg_adj": [f"bg_{a}__{b}" for a, b in ADJ], "bg_rand": [f"bg_{a}__{b}" for a, b in RAND],
              "bg_orig": [f"bg_{a}__{b}" for a, b in ADJ_ORIG]}
    for c in bg.columns:
        bg[f"cnt_{c}"] = bg[c].map(bg[c].value_counts()).to_numpy(np.float32)
    pk, pk2 = pooled_keys(both, tokens), pooled_keys_extra(both, tokens)
    pool_cnt = {}
    for grp, df in {**pk, **pk2}.items():  # count of a code over all member columns of its group
        n = sum(np.bincount(df[c], minlength=df.to_numpy().max() + 1) for c in df.columns)
        for c in df.columns:
            pool_cnt[f"cnt_{c}"] = n[df[c]].astype(np.float32)
    pool = pd.concat(list(pk.values()) + list(pk2.values()) + [pd.DataFrame(pool_cnt)], axis=1)
    blocks["pooled"] = [c for df in pk.values() for c in df.columns]
    blocks["pooled_extra"] = [c for df in pk2.values() for c in df.columns]
    X = pd.concat([X, bg.iloc[:n_tr].reset_index(drop=True), pool.iloc[:n_tr].reset_index(drop=True)], axis=1)
    raw = [c for c in X.columns if c in CSV_ORDER]
    groups = {"pooled": {g: list(df.columns) for g, df in pk.items()},
              "pooled_extra": {g: list(df.columns) for g, df in pk2.items()}}
    return X, y, splits, raw, TE_COLS + helper, blocks, groups


def fold_blocks(f, X, y, tr, va, base_keys, blocks, groups):
    """TE arrays for the base keys (from eda/12's cache) and for each block (cached here)."""
    z = np.load(CACHE / f"fold{f}_s20.npz")
    pos = {k: i for i, k in enumerate(z["keys"])}
    cols = [pos[k] for k in base_keys]
    out = {"base": (z["tr"][:, cols], z["va"][:, cols])}
    # round 1 blocks in fold{f}_gen_s20.npz, round 2 in fold{f}_gen2_s20.npz (so round 1's cache stays valid)
    for tag, bg_blocks, pool_blocks in (("gen", ("bg_adj", "bg_rand"), ("pooled",)),
                                        ("gen2", ("bg_orig",), ("pooled_extra",))):
        path = CACHE / f"fold{f}_{tag}_s20.npz"
        if path.exists():
            g = np.load(path)
            out.update({b: (g[f"{b}_tr"], g[f"{b}_va"]) for b in bg_blocks + pool_blocks})
            continue
        t, save = time.time(), {}
        for b in bg_blocks:
            ks = blocks[b]
            a, v, _ = add_target_encoding(X.iloc[tr][ks], y.iloc[tr], X.iloc[va][ks], X.iloc[va][ks][:1], ks)
            save[f"{b}_tr"] = a[[f"te_{k}" for k in ks]].to_numpy(np.float32)
            save[f"{b}_va"] = v[[f"te_{k}" for k in ks]].to_numpy(np.float32)
        for b in pool_blocks:
            ptr, pva = [], []
            for cols_g in groups[b].values():
                a, (v,) = add_pooled_target_encoding(X.iloc[tr][cols_g].to_numpy(), y.iloc[tr],
                                                     [X.iloc[va][cols_g].to_numpy()])
                ptr.append(a); pva.append(v)
            save[f"{b}_tr"], save[f"{b}_va"] = np.hstack(ptr), np.hstack(pva)
        np.savez(path, **save)
        print(f"  encoded {tag} blocks for fold {f} in {time.time() - t:.0f}s", flush=True)
        out.update({b: (save[f"{b}_tr"], save[f"{b}_va"]) for b in bg_blocks + pool_blocks})
    return out


def run(model, sets, X, y, splits, raw, base_keys, blocks, groups):
    oof, folds, t = np.zeros(len(y)), [], time.time()
    for f, (tr, va) in enumerate(splits):
        E = fold_blocks(f, X, y, tr, va, base_keys, blocks, groups)
        names = ["base"] + sets
        keys = [k for s in names for k in (base_keys if s == "base" else blocks[s])]
        Etr = np.hstack([E[s][0] for s in names])
        Eva = np.hstack([E[s][1] for s in names])
        if model == "glm":
            Rtr, Rva = g12.raw_block(X.iloc[tr], X.iloc[va], raw)
            Ltr, Lva = g12.std(g12.logit(Etr), g12.logit(Eva))
            A, B = np.hstack([Rtr, Ltr]), np.hstack([Rva, Lva])
            m = LogisticRegression(C=1.0, max_iter=500, tol=1e-6, solver="newton-cholesky").fit(A, y.iloc[tr])
            oof[va] = m.decision_function(B)
        else:
            new = [k for s in sets for k in blocks[s]]
            def frame(rows, Em):
                d = pd.concat([X.iloc[rows][raw].reset_index(drop=True),
                               pd.DataFrame(Em, columns=[f"te_{k}" for k in keys])], axis=1)
                if new:  # counts for the new keys (the base LightGBM has none, like eda/13's base)
                    d = pd.concat([d, X.iloc[rows][[f"cnt_{k}" for k in new]].reset_index(drop=True)], axis=1)
                return d
            A, B = frame(tr, Etr), frame(va, Eva)
            p = {**g13.PARAMS, "n_estimators": g13.N_MAIN}
            m = lgb.LGBMClassifier(**p, random_state=f).fit(A, y.iloc[tr])
            oof[va] = m.predict(B, raw_score=True)
        folds.append(roc_auc_score(y.iloc[va], oof[va]))
    return roc_auc_score(y, oof), np.array(folds), A.shape[1], time.time() - t


if __name__ == "__main__":
    model, names = sys.argv[1], sys.argv[2:] or [n for n in VARIANTS if n != "base"]
    X, y, splits, raw, base_keys, blocks, groups = load()
    print(f"adjacent pairs: {len(ADJ)}, random pairs: {RAND[:4]}...; pooled groups: "
          f"{ {g: len(c) for g, c in groups.items()} }", flush=True)
    base = run(model, [], X, y, splits, raw, base_keys, blocks, groups)
    print(f"{model} base{'':14s} CV {base[0]:.5f}  ({base[2]} inputs, {base[3]:.0f}s)", flush=True)
    for n in names:
        r = run(model, VARIANTS[n], X, y, splits, raw, base_keys, blocks, groups)
        print(f"{model} {n:18s} CV {r[0]:.5f}  vs base {(r[0] - base[0]) * 1e5:+6.1f}e-5  "
              f"folds {np.round((r[1] - base[1]) * 1e5).astype(int)}  ({r[2]} inputs, {r[3]:.0f}s)", flush=True)
