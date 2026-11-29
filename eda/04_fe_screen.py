"""EDA part 4: quick feature-engineering screen.

Every variant = baseline features + one idea, trained with the e001 LightGBM settings
on the shared 5 folds. We report pooled OOF AUC, the gain vs baseline and on how many
folds it helped. This is a SCREEN: promising ideas must then become numbered experiments.

No leakage:
- frequency features use train+test+original FEATURES (no labels);
- "original" features use only ORIGINAL labels;
- target encoding is computed inside each training fold with an inner 5-fold split.

Run: uv run python -m eda.04_fe_screen [variant ...]
"""

import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer
from tokenizers import Tokenizer

from common.data import ROOT, basic_features, load_data
from experiments.e001_lgbm_baseline import CONFIG

train, test, splits = load_data()
orig = pd.read_csv(ROOT / "data/original/credit_card_fraud_2026.csv").drop(columns="transaction_id")
raw = pd.concat([pd.read_csv(ROOT / "data/raw/train.csv", dtype=str), pd.read_csv(ROOT / "data/raw/test.csv", dtype=str)], ignore_index=True)
T = "is_fraud"
X0, y, Xt0 = basic_features(train, test)
FEATS = list(X0.columns)
CONT = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]
BOOL = [c for c in FEATS if train[c].dtype == bool]
CAT = [c for c in FEATS if str(X0[c].dtype) == "category"]
ALL = pd.concat([X0, Xt0], ignore_index=True)  # train rows then test rows
n_tr = len(X0)


def split_back(df):
    return df.iloc[:n_tr].reset_index(drop=True), df.iloc[n_tr:].reset_index(drop=True)


# ---------- feature builders: each returns extra columns for ALL (train+test) ----------
def f_count():
    full = pd.concat([ALL[CONT], orig[CONT]])
    return pd.DataFrame({f"cnt_{c}": ALL[c].map(full[c].value_counts()) for c in CONT})


def f_orig_freq():
    out = {}
    for c in CONT + ["customer_age"]:
        out[f"orig_cnt_{c}"] = ALL[c].map(orig[c].value_counts()).fillna(0)
        out[f"orig_fraud_cnt_{c}"] = ALL[c].map(orig.loc[orig[T] == 1, c].value_counts()).fillna(0)
    return pd.DataFrame(out)


def f_flags():
    s = ALL[BOOL].sum(1)
    risk = (ALL["auth_method"] == "No Authentication").astype(int) + ALL["cvv_retry_count"].clip(0, 1) + ALL["is_new_merchant"]
    return pd.DataFrame({"flag_sum": s, "risk_sum": s + risk, "flags_x_risk": s * ALL["merchant_risk_score"]})


_tok = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json"))


def f_tokens():
    out = {}
    for c in ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"]:
        uniq = pd.unique(raw[c])
        ntok = {v: len(_tok.encode(" " + v).ids) for v in uniq}
        first = {v: _tok.encode(" " + v).ids[0] for v in uniq}
        out[f"ntok_{c}"] = raw[c].map(ntok).to_numpy()
        out[f"tok0_{c}"] = raw[c].map(first).to_numpy()
        out[f"ndec_{c}"] = raw[c].str.split(".").str[1].fillna("").str.len().to_numpy()
    return pd.DataFrame(out)


def f_teacher():
    """Logistic regression trained on the ORIGINAL data only; its prediction becomes a feature."""
    Xo = orig[FEATS].copy()
    for c in BOOL:
        Xo[c] = Xo[c].astype(int)
    ct = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), CAT), remainder=StandardScaler())
    lr = make_pipeline(ct, LogisticRegression(C=0.3, max_iter=2000)).fit(Xo, orig[T])
    Xa = ALL.copy()
    for c in CAT:
        Xa[c] = Xa[c].astype(str)
    p = lr.predict_proba(Xa)[:, 1]
    return pd.DataFrame({"teacher_orig_lr": np.log(p / (1 - p))})


EXTRA = {"count": f_count, "orig_freq": f_orig_freq, "flags": f_flags, "tokens": f_tokens, "teacher": f_teacher}


def lgb_fit_predict(X_tr, y_tr, X_va, X_te, w=None):
    m = lgb.LGBMClassifier(**CONFIG, random_state=42).fit(X_tr, y_tr, sample_weight=w)
    return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]


def run(variant):
    X, Xt = X0.copy(), Xt0.copy()
    if variant in EXTRA:
        e_tr, e_te = split_back(EXTRA[variant]())
        X, Xt = pd.concat([X, e_tr], axis=1), pd.concat([Xt, e_te], axis=1)
    if variant == "age_as_cat":
        X["customer_age"] = X["customer_age"].astype("category")
    oof = np.zeros(n_tr)
    aucs = []
    for k, (tr, va) in enumerate(splits):
        X_tr, y_tr, X_va = X.iloc[tr], y.iloc[tr], X.iloc[va]
        w = None
        if variant == "add_original":
            Xo = orig[FEATS].copy()
            for c in BOOL:
                Xo[c] = Xo[c].astype(int)
            for c in CAT:
                Xo[c] = pd.Categorical(Xo[c], categories=X0[c].cat.categories)
            X_tr = pd.concat([X_tr, Xo], ignore_index=True)
            y_tr = pd.concat([y_tr, orig[T]], ignore_index=True)
        if variant == "te_inner" or variant.startswith("te_only_"):
            te_cols = CONT + ["customer_age"] if variant == "te_inner" else [variant.removeprefix("te_only_")]
            X_tr, X_va = X_tr.copy(), X_va.copy()
            inner = StratifiedKFold(5, shuffle=True, random_state=0)
            for c in te_cols:
                col = f"te_{c}"
                X_tr[col] = np.nan
                prior = y_tr.mean()
                for itr, iva in inner.split(X_tr, y_tr):
                    g = pd.DataFrame({"v": X_tr[c].iloc[itr].to_numpy(), "y": y_tr.iloc[itr].to_numpy()}).groupby("v")["y"].agg(["sum", "count"])
                    te = (g["sum"] + 20 * prior) / (g["count"] + 20)
                    X_tr.iloc[iva, X_tr.columns.get_loc(col)] = X_tr[c].iloc[iva].map(te).fillna(prior).to_numpy()
                g = pd.DataFrame({"v": X_tr[c].to_numpy(), "y": y_tr.to_numpy()}).groupby("v")["y"].agg(["sum", "count"])
                te = (g["sum"] + 20 * prior) / (g["count"] + 20)
                X_va[col] = X_va[c].map(te).fillna(prior).to_numpy()
        m = lgb.LGBMClassifier(**CONFIG, random_state=42).fit(X_tr, y_tr, sample_weight=w)
        oof[va] = m.predict_proba(X_va)[:, 1]
        aucs.append(roc_auc_score(y.iloc[va], oof[va]))
    return roc_auc_score(y, oof), np.array(aucs)


if __name__ == "__main__":
    variants = sys.argv[1:] or ["baseline", "count", "orig_freq", "flags", "tokens", "teacher", "add_original", "age_as_cat", "te_inner"]
    base_cv, base_f = run("baseline")
    print(f"{'variant':14s} {'CV':>8s} {'gain':>9s} folds_up  per-fold gain", flush=True)
    print(f"{'baseline':14s} {base_cv:.5f} {'':>9s}", flush=True)
    for v in variants:
        if v == "baseline":
            continue
        t0 = time.time()
        cv, f = run(v)
        d = f - base_f
        print(f"{v:14s} {cv:.5f} {cv - base_cv:+.5f}  {int((d > 0).sum())}/5    {np.round(d, 5).tolist()}  ({time.time() - t0:.0f}s)", flush=True)
