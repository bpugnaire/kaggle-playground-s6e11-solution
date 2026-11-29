"""EDA part 3: generator fingerprints.

Questions:
1. Are competition rows near-copies of original rows? (would allow label transfer = a leak to exploit)
2. Are "novel" values (not in the original) a fraud signal, and does it add up per row?
3. GPT-2 tokenizer fingerprints: does the way numbers split into BPE tokens carry signal?

Run: uv run python -m eda.03_generator
"""

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer

from common.data import ROOT, load_data

pd.set_option("display.width", 220, "display.max_columns", 50)
train, test, splits = load_data()
orig = pd.read_csv(ROOT / "data/original/credit_card_fraud_2026.csv")
raw = pd.read_csv(ROOT / "data/raw/train.csv", dtype=str)
raw_orig = pd.read_csv(ROOT / "data/original/credit_card_fraud_2026.csv", dtype=str)
T = "is_fraud"
FEATS = [c for c in train.columns if c not in ("id", T)]
y = train[T].to_numpy()
CONT = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]


def h(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


h("1. NEAR-COPIES: for rows whose account_balance_usd matches exactly ONE original row, how much of the row matches it?")
g = orig.groupby("account_balance_usd").size()
uniq_vals = g[g == 1].index
o_by_bal = orig.set_index("account_balance_usd").loc[uniq_vals]
sel = train[train.account_balance_usd.isin(uniq_vals)].sample(50_000, random_state=0)
matched = o_by_bal.loc[sel.account_balance_usd].reset_index()
other = [c for c in FEATS if c != "account_balance_usd"]
same = pd.DataFrame({c: sel[c].to_numpy() == matched[c].to_numpy() for c in other})
rand = orig.sample(len(sel), replace=True, random_state=1).reset_index(drop=True)
same_rand = pd.DataFrame({c: sel[c].to_numpy() == rand[c].to_numpy() for c in other})
print(pd.DataFrame({"match_rate_same_balance": same.mean(), "match_rate_random_orig_row": same_rand.mean()}).round(3).to_string())
print(f"label agreement with the matched original row: {(sel[T].to_numpy() == matched[T].to_numpy()).mean():.4f} "
      f"| fraud rate given matched orig row is fraud: {sel[T].to_numpy()[matched[T].to_numpy() == 1].mean():.4f} "
      f"(n={int((matched[T] == 1).sum())}) vs base {y.mean():.4f}")
print(f"number of other columns equal to the matched row: mean {same.sum(1).mean():.2f} vs random {same_rand.sum(1).mean():.2f}")

h("2. NOVEL VALUES (value never seen in the original) as a fraud signal")
novel = pd.DataFrame({c: ~train[c].isin(set(orig[c])) for c in CONT})
print("share novel per column:", novel.mean().round(4).to_dict())
n_novel = novel.sum(1)
print(train.groupby(n_novel)[T].agg(["mean", "size"]).round(4).to_string())
print(f"AUC of #novel columns: {roc_auc_score(y, n_novel):.4f}")
# Is it just because novel values are extreme? Compare within deciles of the column.
for c in ["amount_usd", "account_balance_usd"]:
    dec = pd.qcut(train[c], 10, labels=False, duplicates="drop")
    tab = train.assign(novel=novel[c], dec=dec).groupby(["dec", "novel"])[T].mean().unstack()
    print(f"\n{c}: fraud rate by decile, novel vs copied value")
    print(tab.round(4).T.to_string())

h("3. ORIGINAL VALUE COUNT per value, split by original label (naive-Bayes style)")
for c in CONT:
    cnt_f = train[c].map(orig.loc[orig[T] == 1, c].value_counts()).fillna(0)
    cnt_n = train[c].map(orig.loc[orig[T] == 0, c].value_counts()).fillna(0)
    any_f = cnt_f > 0
    print(f"{c:24s} rows whose value appears in an ORIGINAL FRAUD row: {any_f.mean():.2%} -> fraud rate {y[any_f].mean():.4f} vs {y[~any_f].mean():.4f}")

h("4. GPT-2 TOKENIZATION FINGERPRINTS")
tok = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json"))


def n_tokens(series):
    uniq = pd.unique(series)
    m = {v: len(tok.encode(" " + v).ids) for v in uniq}
    return series.map(m)


for c in CONT + ["customer_age", "card_age_months"]:
    nt = n_tokens(raw[c])
    nt_o = n_tokens(raw_orig[c])
    rate = train.groupby(nt.values)[T].agg(["mean", "size"])
    dist_t = nt.value_counts(normalize=True).sort_index().round(3).to_dict()
    dist_o = nt_o.value_counts(normalize=True).sort_index().round(3).to_dict()
    print(f"\n-- {c}: #tokens share train {dist_t} | orig {dist_o}")
    print("   fraud rate by #tokens:", rate["mean"].round(4).to_dict())
    intpart = raw[c].str.split(".").str[0]
    single = n_tokens(intpart) == 1
    print(f"   integer part is a single GPT-2 token: train {single.mean():.3f} vs orig {(n_tokens(raw_orig[c].str.split('.').str[0]) == 1).mean():.3f}; "
          f"fraud {y[single].mean():.4f} vs {y[~single].mean():.4f}")

h("5. CUSTOMER_AGE SAW-TOOTH: generated share vs original share per age, and fraud rate")
a_t = train.customer_age.value_counts(normalize=True)
a_o = orig.customer_age.value_counts(normalize=True)
r_t = train.groupby("customer_age")[T].mean()
r_o = orig.groupby("customer_age")[T].mean()
age = pd.DataFrame({"share_ratio_train/orig": a_t / a_o, "fraud_train": r_t, "fraud_orig": r_o, "n_train": train.customer_age.value_counts()}).sort_index()
age["single_token"] = [len(tok.encode(f" {a}").ids) == 1 for a in age.index]
print(age.round(3).to_string())
print("corr(share ratio, fraud rate train):", round(age["share_ratio_train/orig"].corr(age["fraud_train"]), 3))
