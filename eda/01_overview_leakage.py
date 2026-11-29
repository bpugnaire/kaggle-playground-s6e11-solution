"""EDA part 1: overview + leakage checks.

Run: uv run python -m eda.01_overview_leakage   (prints a text report)

Leakage = information that predicts the target for a reason that won't hold, or
that is a shortcut (row order, duplicates, ids). In Playground data the usual
suspects are: id/row order, exact duplicate rows (train-train, train-test,
original-train), and formatting artifacts of the synthetic generator.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.data import ROOT, load_data

pd.set_option("display.width", 200, "display.max_columns", 50, "display.max_rows", 100)
train, test, splits = load_data()
orig = pd.read_csv(ROOT / "data/original/credit_card_fraud_2026.csv")
T = "is_fraud"
FEATS = [c for c in train.columns if c not in ("id", T)]
NUM = [c for c in FEATS if pd.api.types.is_numeric_dtype(train[c]) and train[c].dtype != bool]
CAT = [c for c in FEATS if c not in NUM]


def h(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


h("1. SHAPES / TYPES / MISSING")
print(f"train {train.shape}, test {test.shape}, original {orig.shape}")
print(f"fraud rate: train {train[T].mean():.4%}, original {orig[T].mean():.4%}")
print(f"missing: train {train.isna().sum().sum()}, test {test.isna().sum().sum()}, original {orig.isna().sum().sum()}")
print("columns only in original:", set(orig.columns) - set(train.columns), "| only in train:", set(train.columns) - set(orig.columns))
summary = pd.DataFrame({
    "dtype": train[FEATS].dtypes.astype(str),
    "n_unique_train": train[FEATS].nunique(),
    "n_unique_test": test[FEATS].nunique(),
    "n_unique_orig": orig[FEATS].nunique(),
    "min": train[NUM].min(), "max": train[NUM].max(),
    "orig_min": orig[NUM].min(), "orig_max": orig[NUM].max(),
})
print(summary)

h("2. ID / ROW ORDER LEAKAGE")
print(f"train id range {train.id.min()}..{train.id.max()}, test {test.id.min()}..{test.id.max()}, ids contiguous: {train.id.is_monotonic_increasing and test.id.is_monotonic_increasing}")
print(f"AUC of id alone: {roc_auc_score(train[T], train.id):.5f} (0.5 = no signal)")
blocks = train.groupby(pd.qcut(train.id, 20, labels=False))[T].mean()
print("fraud rate by id 5%-block: min {:.4%} max {:.4%} (expected noise std ~{:.4%})".format(
    blocks.min(), blocks.max(), np.sqrt(train[T].mean() * (1 - train[T].mean()) / (len(train) / 20))))
lag = train[T].autocorr(1)
print(f"autocorrelation of target with previous row: {lag:.5f}")

h("3. DUPLICATES")
key = FEATS
d_train = train.duplicated(key, keep=False)
print(f"train rows sharing exact features with another train row: {d_train.sum()}")
if d_train.any():
    g = train[d_train].groupby(key, dropna=False)[T].agg(["size", "mean"])
    print(f"  duplicate groups: {len(g)}, groups with conflicting labels: {((g['mean'] > 0) & (g['mean'] < 1)).sum()}")
    print(f"  fraud rate among duplicated rows: {train.loc[d_train, T].mean():.4%}")
merged = test.merge(train[key + [T]].drop_duplicates(key), on=key, how="inner")
print(f"test rows identical to a train row: {len(merged)}")
orig_key = orig[key + [T]].drop_duplicates(key)
m_tr = train.merge(orig_key, on=key, how="inner", suffixes=("", "_orig"))
m_te = test.merge(orig_key, on=key, how="inner")
print(f"train rows identical to an original row: {len(m_tr)}, test rows: {len(m_te)}")
if len(m_tr):
    print(f"  label agreement train vs original on those rows: {(m_tr[T] == m_tr[T + '_orig']).mean():.4%}")
print(f"original rows duplicated within original: {orig.duplicated(key).sum()}")

h("4. ADVERSARIAL VALIDATION: can a model tell train from test?")
import lightgbm as lgb

adv = pd.concat([train[FEATS].assign(_is_test=0), test[FEATS].assign(_is_test=1)], ignore_index=True)
for c in CAT:
    adv[c] = adv[c].astype("category")
for c in adv.columns:
    if adv[c].dtype == bool:
        adv[c] = adv[c].astype(int)
rng = np.random.default_rng(0)
idx = rng.permutation(len(adv))
cut = len(idx) * 4 // 5
m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=63, verbose=-1)
m.fit(adv.iloc[idx[:cut]].drop(columns="_is_test"), adv["_is_test"].iloc[idx[:cut]])
p = m.predict_proba(adv.iloc[idx[cut:]].drop(columns="_is_test"))[:, 1]
print(f"train-vs-test AUC: {roc_auc_score(adv['_is_test'].iloc[idx[cut:]], p):.4f} (0.5 = same distribution)")

h("5. SYNTHETIC vs ORIGINAL: can a model tell competition rows from original rows?")
so = pd.concat([train[FEATS].sample(len(orig) * 3, random_state=0).assign(_o=0), orig[FEATS].assign(_o=1)], ignore_index=True)
for c in CAT:
    so[c] = so[c].astype("category")
for c in so.columns:
    if so[c].dtype == bool:
        so[c] = so[c].astype(int)
from sklearn.model_selection import cross_val_predict

p = cross_val_predict(lgb.LGBMClassifier(n_estimators=300, verbose=-1), so.drop(columns="_o"), so["_o"], cv=5, method="predict_proba")[:, 1]
print(f"synthetic-vs-original AUC: {roc_auc_score(so['_o'], p):.4f} (high = generator left fingerprints)")
imp = pd.Series(lgb.LGBMClassifier(n_estimators=300, verbose=-1).fit(so.drop(columns="_o"), so["_o"]).booster_.feature_importance("gain"),
                index=so.columns.drop("_o")).sort_values(ascending=False)
print("most distinguishing features (gain share):")
print((imp / imp.sum()).head(10).round(3).to_string())

h("6. NUMBER FORMATTING ARTIFACTS (decimals, rounding)")
raw = pd.read_csv(ROOT / "data/raw/train.csv", dtype=str)
raw_orig = pd.read_csv(ROOT / "data/original/credit_card_fraud_2026.csv", dtype=str)
for c in NUM:
    dec = raw[c].str.split(".").str[1].fillna("").str.len()
    dec_o = raw_orig[c].str.split(".").str[1].fillna("").str.len()
    dist = dec.value_counts(normalize=True).sort_index()
    if dist.size > 1:
        rate = train.groupby(dec.values)[T].mean()
        print(f"{c:28s} decimals train {dict(dist.round(4))} | orig {dict(dec_o.value_counts(normalize=True).sort_index().round(4))} | fraud rate by #dec {dict(rate.round(4))}")
print("\n(also check trailing zero: '12.30' style is dropped by float parsing; the raw strings show how values were written)")
for c in NUM:
    s = raw[c]
    tz = s.str.contains(r"\.\d*0$", regex=True).mean()
    if tz > 0:
        print(f"{c:28s} share of values ending with 0 after the dot: {tz:.4f}")

h("7. TARGET COLUMN FORMAT")
print("raw is_fraud strings in train:", raw[T].value_counts().to_dict())
