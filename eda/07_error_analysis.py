"""EDA 07 - error analysis of our best stack (s003) on its out-of-fold predictions.

Question: is there fraud our models systematically miss, and does it live in a column or in a PAIR of
columns (an interaction an additive model can't see)?

1. Where do frauds land? Rank of every fraud among all rows; "missed" = fraud in the bottom 50%.
   Profile of missed frauds vs all frauds, and of "false alarms" (non-frauds in the top 1%).
2. Calibration test per column and per pair of columns (continuous columns cut into 10 quantile bins).
   In each cell compare observed frauds O with the model's expected frauds E = sum(p), variance
   V = sum(p(1-p)). If the model captured everything about that column/pair, chi2 = sum((O-E)^2/V)
   is about the number of cells. A big excess means a pattern the model under- or over-predicts:
   a candidate feature. Pairs get the extra test "beyond both single columns" (chi2_pair - chi2_a - chi2_b).
Uses only OOF predictions (each row predicted by a model that never saw it), no test labels.

Run: uv run python -m eda.07_error_analysis | tee eda/outputs/07_error_analysis.txt
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist

from common.cv import ARTIFACTS
from common.data import TARGET, load_data

STACK = "s003_stack"
MIN_CELL_E = 5  # skip cells with fewer than 5 expected frauds (chi2 unreliable there)

train, _, _ = load_data()
y = train[TARGET].to_numpy()
p = np.load(ARTIFACTS / STACK / "oof_preds.npy")
cols = [c for c in train.columns if c not in ("id", TARGET)]

# discretised view: categoricals/low-cardinality as is, continuous columns in 10 quantile bins
D = pd.DataFrame(index=train.index)
for c in cols:
    if train[c].nunique() <= 25 or train[c].dtype == object or str(train[c].dtype) == "str":
        D[c] = train[c].astype(str)
    else:
        D[c] = pd.qcut(train[c], 10, duplicates="drop").astype(str)

print(f"{STACK}: {len(y)} rows, {y.sum()} frauds, OOF mean p {p.mean():.4f} vs fraud rate {y.mean():.4f}\n")

# ---- 1. where do frauds land -------------------------------------------------------------------
rank = pd.Series(p).rank(pct=True).to_numpy()
fr = rank[y == 1]
print("Fraud ranks (percentile of score among all rows):")
for q in [0.99, 0.95, 0.9, 0.75, 0.5]:
    print(f"  frauds scored above the {q:.0%} percentile: {(fr > q).mean():.1%}")
missed = (y == 1) & (rank < 0.5)
alarm = (y == 0) & (rank > 0.99)
print(f"missed frauds (bottom 50%): {missed.sum()} ({missed.sum() / y.sum():.1%} of frauds)")
print(f"false alarms (non-fraud in top 1%): {alarm.sum()} ({alarm.sum() / (rank > 0.99).sum():.1%} of the top 1%)\n")


def profile(mask, ref_mask, name, top=12):
    rows = []
    for c in cols:
        a = D.loc[mask, c].value_counts(normalize=True)
        b = D.loc[ref_mask, c].value_counts(normalize=True)
        for v in a.index:
            if (D.loc[mask, c] == v).sum() >= 30:
                rows.append((c, v, a[v], b.get(v, 0.0), a[v] / max(b.get(v, 0.0), 1e-9)))
    t = pd.DataFrame(rows, columns=["column", "value", "share_group", "share_ref", "lift"])
    t = t[(t.lift > 1.5) | (t.lift < 0.67)].sort_values("lift", key=lambda s: -abs(np.log(s)))
    print(f"{name}: values most over/under-represented (share in group vs reference)")
    print(t.head(top).to_string(index=False, float_format=lambda x: f"{x:.3f}"), "\n")


profile(missed, y == 1, "MISSED frauds vs all frauds")
profile(alarm, y == 0, "FALSE ALARMS vs all non-frauds")

# ---- 2. calibration chi2 per column and per pair ------------------------------------------------
V_all = p * (1 - p)


def chi2_of(keys):
    g = pd.DataFrame({"k": keys, "o": y, "e": p, "v": V_all}).groupby("k", observed=True).sum()
    g = g[g.e >= MIN_CELL_E]
    x = ((g.o - g.e) ** 2 / g.v).sum()
    worst = g.assign(ratio=g.o / g.e, z=(g.o - g.e) / np.sqrt(g.v)).sort_values("z", key=abs, ascending=False)
    return x, len(g), worst


single = {}
print("Per column: chi2 / cells (about 1 = the model already captures this column)")
for c in cols:
    x, k, w = chi2_of(D[c].to_numpy())
    single[c] = x
    print(f"  {c:30s} chi2 {x:8.1f}  cells {k:3d}  ratio {x / max(k, 1):5.2f}  p={chi2_dist.sf(x, k):.1e}")

rows = []
for a, b in combinations(cols, 2):
    keys = D[a].to_numpy() + "|" + D[b].to_numpy()
    x, k, w = chi2_of(keys)
    extra = x - single[a] - single[b]
    top = w.iloc[0]
    rows.append((a, b, x, k, extra, chi2_dist.sf(x, k), w.index[0], top.o, top.e, top.z))
P = pd.DataFrame(rows, columns=["a", "b", "chi2", "cells", "extra_vs_singles", "p", "worst_cell", "O", "E", "z"])
n_tests = len(P)
P["significant"] = P.p < 0.01 / n_tests  # Bonferroni over all pairs
print(f"\nPairs: {n_tests} tested, {P.significant.sum()} significant after Bonferroni (p < {0.01 / n_tests:.1e})")
print("Top 15 pairs by chi2 / cells:")
P["ratio"] = P.chi2 / P.cells
print(P.sort_values("ratio", ascending=False).head(15)[["a", "b", "chi2", "cells", "ratio", "extra_vs_singles", "p",
                                                         "worst_cell", "O", "E", "z"]].to_string(
    index=False, float_format=lambda x: f"{x:.3g}"))
