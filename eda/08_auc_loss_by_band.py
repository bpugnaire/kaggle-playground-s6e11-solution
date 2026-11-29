"""EDA 08 - where is s003's AUC lost? Split the 'wrong-order' (fraud below non-fraud) pairs by the
score band of the fraud and of the non-fraud, and measure the AUC inside each band (how well the model
separates rows that it already scores alike). OOF predictions only.

Run: uv run python -m eda.08_auc_loss_by_band | tee eda/outputs/08_auc_loss_by_band.txt
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.cv import ARTIFACTS
from common.data import TARGET, load_data

train, _, _ = load_data()
y = train[TARGET].to_numpy()
p = np.load(ARTIFACTS / "s003_stack" / "oof_preds.npy")
r = pd.Series(p).rank(pct=True).to_numpy()
P, N = y.sum(), (1 - y).sum()

# for every fraud: number of non-frauds scored above it (= its share of the lost AUC)
order = np.argsort(p)
neg_cum = np.cumsum(1 - y[order])            # non-frauds at or below each position
neg_above = np.empty(len(y)); neg_above[order] = N - neg_cum
lost = neg_above[y == 1]
print(f"AUC {roc_auc_score(y, p):.5f}; lost AUC = {lost.sum() / (P * N):.5f}\n")

bands = [0, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0]
lab = [f"{a:.1%}-{b:.1%}" for a, b in zip(bands[:-1], bands[1:])]
fb = pd.cut(r[y == 1], bands, labels=lab)
t = pd.DataFrame({"band": fb, "lost": lost}).groupby("band", observed=False).agg(frauds=("lost", "size"), lost=("lost", "sum"))
t["share_of_lost_auc"] = t.lost / lost.sum()
rows_in = pd.cut(r, bands, labels=lab).value_counts().reindex(lab)
t["rows"] = rows_in.to_numpy()
t["fraud_rate"] = t.frauds / t.rows
print("Lost AUC by the FRAUD's score band (a fraud loses AUC for every non-fraud ranked above it):")
print(t[["rows", "frauds", "fraud_rate", "share_of_lost_auc"]].to_string(float_format=lambda x: f"{x:.3f}"), "\n")

print("AUC inside each band (can we re-order rows the model scores alike?):")
for a, b in zip(bands[:-1], bands[1:]):
    m = (r > a) & (r <= b)
    if 0 < y[m].sum() < m.sum():
        print(f"  {a:6.1%}-{b:6.1%}: rows {m.sum():6d} frauds {y[m].sum():5d} within-band AUC {roc_auc_score(y[m], p[m]):.4f}")
