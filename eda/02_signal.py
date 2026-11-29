"""EDA part 2: where is the signal, and how did the generator change the original?

Run: uv run python -m eda.02_signal
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.data import ROOT, load_data

pd.set_option("display.width", 220, "display.max_columns", 50, "display.max_rows", 200)
train, test, splits = load_data()
orig = pd.read_csv(ROOT / "data/original/credit_card_fraud_2026.csv")
T = "is_fraud"
FEATS = [c for c in train.columns if c not in ("id", T)]
NUM = [c for c in FEATS if pd.api.types.is_numeric_dtype(train[c]) and train[c].dtype != bool]
BOOL = [c for c in FEATS if train[c].dtype == bool]
CAT = [c for c in FEATS if c not in NUM and c not in BOOL]
fold_id = np.empty(len(train), int)
for k, (_, va) in enumerate(splits):
    fold_id[va] = k


def h(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def oof_target_mean(col_values, y, smoothing=20):
    """Out-of-fold mean target per value (so the AUC isn't inflated by seeing its own label)."""
    out = np.zeros(len(y))
    prior = y.mean()
    for k in range(5):
        tr, va = fold_id != k, fold_id == k
        g = pd.DataFrame({"v": col_values[tr], "y": y[tr]}).groupby("v")["y"].agg(["sum", "count"])
        te = (g["sum"] + prior * smoothing) / (g["count"] + smoothing)
        out[va] = pd.Series(col_values[va]).map(te).fillna(prior).to_numpy()
    return out


y = train[T].to_numpy()
yo = orig[T].to_numpy()

h("1. SINGLE-FEATURE AUC (numeric: raw value, |AUC-0.5| shown; every feature: OOF target mean per exact value)")
rows = []
for c in FEATS:
    v = train[c].astype(str).to_numpy() if c in CAT else train[c].to_numpy()
    raw_auc = roc_auc_score(y, train[c].astype(float)) if c not in CAT else np.nan
    te_auc = roc_auc_score(y, oof_target_mean(v, y))
    o_auc = roc_auc_score(yo, orig[c].astype(float)) if c not in CAT else np.nan
    rows.append((c, raw_auc, te_auc, o_auc))
r = pd.DataFrame(rows, columns=["feature", "auc_raw", "auc_value_te", "auc_raw_original"]).set_index("feature")
r["strength"] = (r["auc_value_te"] - 0.5).abs()
print(r.sort_values("strength", ascending=False).round(4))

h("2. CATEGORICAL / BOOLEAN FRAUD RATES (train vs original)")
for c in CAT + BOOL:
    t = train.groupby(c)[T].agg(["mean", "size"]).rename(columns={"mean": "rate_train", "size": "n_train"})
    o = orig.groupby(c)[T].agg(["mean", "size"]).rename(columns={"mean": "rate_orig", "size": "n_orig"})
    o.index = o.index.astype(t.index.dtype) if c in BOOL else o.index
    d = t.join(o)
    d["share_train"] = d["n_train"] / len(train)
    d["share_orig"] = d["n_orig"] / len(orig)
    print(f"\n-- {c}")
    print(d[["share_train", "share_orig", "rate_train", "rate_orig", "n_train"]].round(4).to_string())

h("3. BOOLEAN FLAGS COMPOUND")
flag_sum = train[BOOL].sum(axis=1)
print(train.groupby(flag_sum)[T].agg(["mean", "size"]).round(4).to_string())
print(f"AUC of flag count alone: {roc_auc_score(y, flag_sum):.4f}")

h("4. NUMERIC SHAPE: fraud rate by decile (train) vs same bins in original")
for c in NUM:
    if train[c].nunique() <= 12:
        t = train.groupby(c)[T].agg(["mean", "size"])
        o = orig.groupby(c)[T].mean()
        print(f"\n-- {c} (discrete)")
        print(pd.DataFrame({"rate_train": t["mean"], "n": t["size"], "rate_orig": o}).round(4).T.to_string())
        continue
    q = np.unique(np.quantile(train[c], np.linspace(0, 1, 11)))
    bt = pd.cut(train[c], q, include_lowest=True)
    bo = pd.cut(orig[c], q, include_lowest=True)
    t = train.groupby(bt, observed=True)[T].mean()
    o = orig.groupby(bo, observed=True)[T].mean()
    print(f"\n-- {c}")
    print(pd.DataFrame({"rate_train": t, "rate_orig": o}).round(4).T.to_string())

h("5. DID THE GENERATOR COPY EXACT VALUES FROM THE ORIGINAL?")
for c in NUM:
    vals_o = set(orig[c])
    in_o = train[c].isin(vals_o)
    in_o_test = test[c].isin(vals_o)
    print(f"{c:28s} train values present in original: {in_o.mean():7.2%} (test {in_o_test.mean():7.2%}) "
          f"| fraud rate: in-orig {train.loc[in_o, T].mean():.4f} vs not {train.loc[~in_o, T].mean() if (~in_o).any() else float('nan'):.4f}")

h("6. ORIGINAL LOOKUP: does the original's label for the same exact value predict the train label?")
print("(feature = fraud rate in ORIGINAL among rows with the same value; uses only original labels, so no leak)")
for c in NUM + CAT:
    g = orig.groupby(c)[T].agg(["mean", "count"])
    m = train[c].map(g["mean"])
    cnt = train[c].map(g["count"]).fillna(0)
    cov = m.notna().mean()
    if cov == 0:
        continue
    auc = roc_auc_score(y[m.notna()], m[m.notna()]) if m.notna().sum() > 1000 and y[m.notna()].std() > 0 else np.nan
    print(f"{c:28s} coverage {cov:7.2%}  AUC on covered rows {auc:.4f}  median orig matches per row {cnt[m.notna()].median():.0f}")

h("7. VALUE FREQUENCY: are rare values more (or less) fraudulent?")
full = pd.concat([train[FEATS], test[FEATS]])
for c in NUM:
    if train[c].nunique() < 50:
        continue
    freq = train[c].map(full[c].value_counts())
    q = pd.qcut(freq.rank(method="first"), 5, labels=["rarest", "q2", "q3", "q4", "most common"])
    print(f"{c:28s} AUC(count) {roc_auc_score(y, freq):.4f} | fraud rate by frequency quintile: "
          f"{train.groupby(q, observed=True)[T].mean().round(4).to_dict()}")

h("8. ROUNDED VALUES (trailing zero, i.e. written with 1 decimal) vs fraud")
raw = pd.read_csv(ROOT / "data/raw/train.csv", dtype=str)
for c in ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]:
    one_dec = raw[c].str.split(".").str[1].str.len() == 1
    integer_part_round = (train[c] % 1 == 0)
    a, b = train.loc[one_dec, T], train.loc[~one_dec, T]
    se = np.sqrt(a.mean() * (1 - a.mean()) / len(a) + b.mean() * (1 - b.mean()) / len(b))
    print(f"{c:28s} 1-decimal rows {one_dec.mean():.2%}: fraud {a.mean():.4f} vs {b.mean():.4f} (z={(a.mean() - b.mean()) / se:.1f}); "
          f"integer values {integer_part_round.mean():.2%}")

h("9. NUMERIC CORRELATIONS (train vs original), top changed pairs")
ct = train[NUM].corr()
co = orig[NUM].corr()
diff = (ct - co).abs().where(np.triu(np.ones(ct.shape, bool), 1)).stack().sort_values(ascending=False)
print("largest |corr_train - corr_orig|:")
for (a, b), d in diff.head(10).items():
    print(f"  {a} x {b}: train {ct.loc[a, b]:+.3f} orig {co.loc[a, b]:+.3f}")
print("strongest train correlations:")
for (a, b), v in ct.where(np.triu(np.ones(ct.shape, bool), 1)).stack().abs().sort_values(ascending=False).head(8).items():
    print(f"  {a} x {b}: {ct.loc[a, b]:+.3f}")
