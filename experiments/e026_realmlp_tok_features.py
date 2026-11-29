"""e026 - RealMLP with e017's engineered features, no label smoothing, 64 epochs (Mac GPU).

Parent: e024 (RealMLP raw, CV 0.94211). THREE changes, bundled on purpose (each Mac run takes ~1-2 h;
if this helps we can separate the effects later):
1. features = e017's: raw + TE of 5 cols + TE of integer/decimal parts + TE of GPT-2 token keys
   (fitted inside each training fold; the raw helper keys are dropped before the model);
2. use_ls=False: e024's label smoothing squashed its logits (std ~0.45) and shifted them per fold,
   which cost ~0.0014 of pooled AUC;
3. n_epochs 32 -> 64 (RealMLP-TD's default is 256; more epochs usually help neural nets).
Why: the top Playground RealMLPs all used the engineered features (S6E7, S6E8, S6E9); on raw features
e024 was different (0.86 rank-corr with e022) but too weak to add to the stack.

Best epoch is chosen on RealMLP's internal 20% split of the TRAINING rows, never on the scored fold.

Run: uv run python -m experiments.e026_realmlp_tok_features
"""

import os

import torch

from common.cv import run_cv
from common.features import add_target_encoding
from experiments.e007_xgb_te5 import TE_COLS
from experiments.e019_xgb_tok_catcopies import load_e017_features

KAGGLE_PIP = ["pytabkit==1.8.0"]
KAGGLE_GPU = "NvidiaTeslaT4"

EXP_ID = "e026_realmlp_tok_features"
DESCRIPTION = "RealMLP-TD on e017 features (TE + parts + GPT-2 tokens), no label smoothing, 64 epochs"
CONFIG = {"package": "pytabkit==1.8.0", "model": "RealMLP_TD_Classifier", "n_epochs": 64, "batch_size": 2048,
          "use_ls": False, "val_metric_name": "1-auc_ovr", "features": "e017 (TE5 + part TE + GPT-2 token TE)"}


def make_fit_predict(helper):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        from pytabkit import RealMLP_TD_Classifier

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, TE_COLS + helper, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        if os.environ.get("S6E11_ON_KAGGLE"):
            device = "cuda"
        else:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = RealMLP_TD_Classifier(device=device, random_state=seed, n_epochs=CONFIG["n_epochs"],
                                      batch_size=CONFIG["batch_size"], use_ls=CONFIG["use_ls"],
                                      val_metric_name=CONFIG["val_metric_name"])
        model.fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_test)[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits, CONFIG)
