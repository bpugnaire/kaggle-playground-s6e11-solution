"""Model functions shared by several experiments."""

import os

import numpy as np
import pandas as pd

from common.features import add_pooled_target_encoding, add_target_encoding


def make_xgb_te_fit_predict(xgb_params, te_cols, drop_cols=()):
    """fit_predict for: target-encode `te_cols` inside the fold, drop `drop_cols` (helper keys that
    exist only to be encoded), then fit XGBoost with `xgb_params`. This is e012's recipe, generalised."""
    drop_cols = list(drop_cols)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, te_cols, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=drop_cols) for d in (X_tr, X_va, X_test))
        device = "cuda" if os.environ.get("S6E11_ON_KAGGLE") else "cpu"
        model = xgb.XGBClassifier(**xgb_params, device=device, random_state=seed)
        model.fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]

    return fit_predict


def useful_keys(keys, X, source_cols):
    """Drop helper keys that are constant or identical in size to the exact value they come from
    (their target encoding would repeat te_<col>)."""
    keep = []
    for k in keys.columns:
        src = next(c for c in source_cols if k.endswith("_" + c))
        n = keys[k].nunique()
        if 1 < n < X[src].nunique():
            keep.append(k)
    return keys[keep]


def make_realmlp_fit_predict(realmlp_params, te_cols=(), helper_cols=()):
    """fit_predict for RealMLP-TD (pytabkit): optional target encoding of `te_cols` inside the fold,
    drop the helper keys, then fit RealMLP with `realmlp_params` (n_epochs, batch_size, use_ls, ...).
    Device: CUDA on Kaggle, else the Mac GPU (MPS) if available. Same recipe as e026."""
    te_cols, helper_cols = list(te_cols), list(helper_cols)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import torch
        from pytabkit import RealMLP_TD_Classifier

        if te_cols:
            X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, te_cols, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper_cols) for d in (X_tr, X_va, X_test))
        if os.environ.get("S6E11_DEVICE"):  # manual override, e.g. S6E11_DEVICE=cpu when MPS crashes
            device = os.environ["S6E11_DEVICE"]
        elif os.environ.get("S6E11_ON_KAGGLE"):
            device = "cuda"
        else:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = RealMLP_TD_Classifier(device=device, random_state=seed, **realmlp_params)
        model.fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]

    return fit_predict


def make_gbdt_te_fit_predict(make_model, te_cols, helper_cols=()):
    """Like make_xgb_te_fit_predict but for any sklearn-style GBDT: `make_model(X_tr, seed)` returns
    an unfitted model (it can look at X_tr, e.g. to list CatBoost's categorical columns)."""
    helper_cols = list(helper_cols)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, list(te_cols), smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper_cols) for d in (X_tr, X_va, X_test))
        model = make_model(X_tr, seed)
        model.fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]

    return fit_predict


def make_pooled_tree_fit_predict(make_model, keys, helper, groups, n_seeds=1):
    """fit_predict for any tree model on e063's inputs: raw columns + TE of `keys` (e017 keys + digit keys) +
    the row counts already in X + pooled token TEs (`groups`). `make_model(X_tr, seed)` returns an unfitted
    sklearn-style classifier. n_seeds > 1 = a bag: each seed gets its own TE inner folds and model seed, and the
    log-odds are averaged. Encodings are fitted on the fold's training rows only (inner folds for those rows)."""
    pool_cols = [c for cols in groups.values() for c in cols]
    logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))

    def inputs(X_tr, y_tr, X_va, X_test, s):
        P = [[], [], []]
        for cols in groups.values():
            a, (b, c) = add_pooled_target_encoding(X_tr[cols].to_numpy(), y_tr,
                                                   [X_va[cols].to_numpy(), X_test[cols].to_numpy()], seed=s)
            for i, arr in enumerate((a, b, c)):
                P[i].append(arr)
        out = []
        for i, d in enumerate(add_target_encoding(X_tr, y_tr, X_va, X_test, keys, smoothing=20, seed=s)):
            d = d.drop(columns=list(helper) + pool_cols)
            te = pd.DataFrame(np.hstack(P[i]), columns=[f"te_{c}" for c in pool_cols], index=d.index)
            out.append(pd.concat([d, te], axis=1))
        return out

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        z_va, z_te = np.zeros(len(X_va)), np.zeros(len(X_test))
        for s in range(n_seeds):
            tr, va, te = inputs(X_tr, y_tr, X_va, X_test, seed + s)
            m = make_model(tr, seed + s).fit(tr, y_tr)
            z_va += logit(m.predict_proba(va)[:, 1]) / n_seeds
            z_te += logit(m.predict_proba(te)[:, 1]) / n_seeds
        sig = lambda v: 1 / (1 + np.exp(-v))
        return sig(z_va), sig(z_te)
    return fit_predict
