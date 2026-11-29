"""e065 - RealMLP (neural net) on e063's inputs: raw + TE of e017 keys and digit keys + counts + pooled token TEs.

Parent: e026 (RealMLP on e017 features, CV 0.94995). One change: the input set = the one that works best for the
trees (e063): + digit keys, + log row count of every encoded key, + pooled token encodings and their log counts.
Settings = e026 (RealMLP-TD from pytabkit, 64 epochs, batch 2048, no label smoothing, best epoch picked by AUC on
pytabkit's own validation split of the TRAINING rows; the scored fold is never seen).
Why: a different model family for the stack. s008's three members are two GLM-based models and a tree model; the
old RealMLP (e026/e028) was the least correlated decent member (0.98 rank-corr) but had the old features.
Seed noise of RealMLP ~0.0005 (e030 vs e026): judge it by what it adds to the stack, not by its own CV.

Run: uv run python -m experiments.e065_realmlp_pooled
"""

import os

import numpy as np
import pandas as pd

from common.cv import run_cv
from common.features import add_pooled_target_encoding, add_target_encoding
from experiments.e063_lgbm_pooled_tokens import load_features as load_e063

EXP_ID = "e065_realmlp_pooled"
DESCRIPTION = "RealMLP (e026 settings) on e063's inputs: raw + TE (e017 + digit keys) + log counts + pooled token TEs"
CONFIG = {"package": "pytabkit", "model": "RealMLP_TD_Classifier", "n_epochs": 64, "batch_size": 2048,
          "use_ls": False, "val_metric_name": "1-auc_ovr", "features": "e063 (counts as log1p)"}


def make_fit_predict(keys, helper, groups):
    pool_cols = [c for cols in groups.values() for c in cols]

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import torch
        from pytabkit import RealMLP_TD_Classifier

        P = [[], [], []]
        for cols in groups.values():
            a, (b, c) = add_pooled_target_encoding(X_tr[cols].to_numpy(), y_tr,
                                                   [X_va[cols].to_numpy(), X_test[cols].to_numpy()], seed=seed)
            for i, arr in enumerate((a, b, c)):
                P[i].append(arr)
        frames = add_target_encoding(X_tr, y_tr, X_va, X_test, keys, smoothing=20, seed=seed)
        out = []
        for i, d in enumerate(frames):
            d = d.drop(columns=helper + pool_cols)
            cnt = [c for c in d.columns if c.startswith("cnt_")]
            d[cnt] = np.log1p(d[cnt].astype(float))
            te = pd.DataFrame(np.hstack(P[i]), columns=[f"te_{c}" for c in pool_cols], index=d.index)
            out.append(pd.concat([d, te], axis=1))
        device = os.environ.get("S6E11_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
        model = RealMLP_TD_Classifier(device=device, random_state=seed, n_epochs=CONFIG["n_epochs"],
                                      batch_size=CONFIG["batch_size"], use_ls=CONFIG["use_ls"],
                                      val_metric_name=CONFIG["val_metric_name"])
        model.fit(out[0], y_tr)
        return model.predict_proba(out[1])[:, 1], model.predict_proba(out[2])[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, keys, helper, groups = load_e063()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(keys, helper, groups), X, y, X_test, splits,
           {**CONFIG, "te_keys": keys, "pooled_groups": groups})
