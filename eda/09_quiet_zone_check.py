"""EDA 09 - did the "quiet zone" experiments (e038-e042) help where s003 loses AUC?

For each experiment: pooled CV and per-fold change vs its parent; AUC inside s003's 50-95% score band
(the quiet zone, eda/08) for the experiment's own predictions vs the parent's; and the fold-honest
stacked CV when the experiment is added to s003's members.

Run: uv run python -m eda.09_quiet_zone_check | tee eda/outputs/09_quiet_zone_check.txt
"""

import importlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.cv import ARTIFACTS
from common.data import TARGET, load_data

ec = importlib.import_module("eda.05_ensemble_check")
EXPS = {"e038_cascade_quiet_zone": "s003_stack", "e039_xgb_rank_pairwise": "e017_xgb_parts_gpt2tok",
        "e040_xgb_ratio_features": "e017_xgb_parts_gpt2tok", "e041_xgb_isoforest": "e017_xgb_parts_gpt2tok",
        "e042_xgb_pseudo_labels": "e017_xgb_parts_gpt2tok"}
MEMBERS = ["e022_xgb_tok_downsample_bag", "e033_logreg_tok_tunedC", "e028_realmlp_tok_32ep",
           "e035_catboost_tok_features"]

train, _, splits = load_data()
y = train[TARGET].to_numpy()
oof = lambda m: np.load(ARTIFACTS / m / "oof_preds.npy")
folds = lambda m: np.array(json.loads((ARTIFACTS / m / "meta.json").read_text())["fold_aucs"])
r = pd.Series(oof("s003_stack")).rank(pct=True).to_numpy()
quiet = (r > 0.5) & (r <= 0.95)
base_stack, *_ = ec.stack_cv(np.column_stack([ec.logit(oof(m)) for m in MEMBERS]), y, splits)
print(f"quiet zone = s003 rank 50-95%: {quiet.sum()} rows, {y[quiet].sum()} frauds; s003 stack CV {base_stack:.5f}\n")

for e, parent in EXPS.items():
    if not (ARTIFACTS / e / "meta.json").exists():
        print(f"{e}: not run"); continue
    d = folds(e) - folds(parent)
    qa, qp = roc_auc_score(y[quiet], oof(e)[quiet]), roc_auc_score(y[quiet], oof(parent)[quiet])
    st, *_ = ec.stack_cv(np.column_stack([ec.logit(oof(m)) for m in MEMBERS + [e]]), y, splits)
    print(f"{e}  CV {roc_auc_score(y, oof(e)):.5f} vs {parent} {roc_auc_score(y, oof(parent)):.5f}  "
          f"Δ {d.mean():+.5f} ({(d > 0).sum()}/5)  folds {np.round(d, 5)}")
    print(f"    quiet-zone AUC {qa:.4f} vs parent {qp:.4f}   | stack + it: {st:.5f} ({st - base_stack:+.5f})")
