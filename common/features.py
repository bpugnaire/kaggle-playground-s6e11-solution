"""Feature helpers that need the target, written so they can't leak.

Call them INSIDE an experiment's fit_predict, i.e. on one fold's training rows only.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def _encoding(values, y, prior, smoothing):
    g = pd.DataFrame({"v": values, "y": y}).groupby("v")["y"].agg(["sum", "count"])
    return (g["sum"] + smoothing * prior) / (g["count"] + smoothing)


def add_target_encoding(X_tr, y_tr, X_va, X_test, cols, smoothing=20, n_inner=5, seed=0):
    """Add `te_<col>` = smoothed fraud rate of each exact value of <col>.

    - Training rows get "out-of-fold" encodings from an inner 5-fold split, so a row's
      own label is never used to build its own feature (otherwise the model would trust
      the feature far too much).
    - Validation and test rows get the encoding from all the training rows.
    - Smoothing pulls rare values towards the overall fraud rate: a value seen 3 times
      with 1 fraud is not really "33% fraud".
    Same method as the FE screen (eda/04_fe_screen.py, variant te_inner).
    """
    X_tr, X_va, X_test = X_tr.copy(), X_va.copy(), X_test.copy()
    y_arr = np.asarray(y_tr)
    prior = y_arr.mean()
    inner = list(StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(X_tr, y_arr))
    for c in cols:
        v = X_tr[c].to_numpy()
        te_tr = np.empty(len(X_tr))
        for itr, iva in inner:
            te = _encoding(v[itr], y_arr[itr], prior, smoothing)
            te_tr[iva] = pd.Series(v[iva]).map(te).fillna(prior).to_numpy()
        te = _encoding(v, y_arr, prior, smoothing)
        X_tr[f"te_{c}"] = te_tr
        X_va[f"te_{c}"] = X_va[c].map(te).fillna(prior).to_numpy()
        X_test[f"te_{c}"] = X_test[c].map(te).fillna(prior).to_numpy()
    return X_tr, X_va, X_test


# ---------- features that don't use the target (safe to compute on train+test together) ----------

def count_encoding(X, X_test, cols, extra=None):
    """`cnt_<col>` = how often each exact value appears in train + test (+ `extra`, e.g. the
    original dataset). Uses no labels. Synthetic data reuses values, and how often a value is
    reused can carry signal."""
    X, X_test = X.copy(), X_test.copy()
    for c in cols:
        parts = [X[c], X_test[c]] + ([extra[c]] if extra is not None else [])
        counts = pd.concat(parts).value_counts()
        X[f"cnt_{c}"] = X[c].map(counts).to_numpy()
        X_test[f"cnt_{c}"] = X_test[c].map(counts).to_numpy()
    return X, X_test


def number_parts(cols):
    """Split each number, as written in the CSV, into its integer part and its decimal digits.

    The generator writes numbers token by token (GPT-2 style), so "123" and ".45" are produced
    in separate steps and can carry signal separately. Reads the raw text so "1.50" and "1.5"
    stay different. Returns (train_parts, test_parts) DataFrames with columns
    int_<col> (integer) and dec_<col> (decimal digits as a code; same codes in train and test).
    Uses no labels.
    """
    from common.data import RAW

    tr = pd.read_csv(RAW / "train.csv", dtype=str, usecols=cols)
    te = pd.read_csv(RAW / "test.csv", dtype=str, usecols=cols)
    both = pd.concat([tr, te], ignore_index=True)
    out = pd.DataFrame(index=both.index)
    for c in cols:
        s = both[c].str.split(".", n=1)
        out[f"int_{c}"] = s.str[0].astype(np.int64)
        out[f"dec_{c}"] = pd.factorize(s.str[1].fillna(""))[0]
    return out.iloc[: len(tr)].reset_index(drop=True), out.iloc[len(tr):].reset_index(drop=True)


def rounding_keys(X, X_test, steps):
    """Coarser versions of numeric columns: key = floor(value / step), e.g. amount rounded down to $10.
    `steps` = {column: [step, ...]}. Returns (train_keys, test_keys) with columns rnd<step>_<col>.
    Nearby values then share one key, so the fraud rate per key is estimated from more rows than
    the fraud rate per exact value. Uses no labels."""
    out_tr, out_te = {}, {}
    for c, ss in steps.items():
        for s in ss:
            name = f"rnd{s:g}_{c}"
            out_tr[name] = np.floor(X[c].to_numpy() / s + 1e-9).astype(np.int64)
            out_te[name] = np.floor(X_test[c].to_numpy() / s + 1e-9).astype(np.int64)
    return pd.DataFrame(out_tr, index=X.index), pd.DataFrame(out_te, index=X_test.index)


def gpt2_token_keys(cols, n_positions=4):
    """GPT-2 tokens of each number as written in the CSV, with a leading space (" 61.16"), the way
    a GReaT-style generator writes "amount_usd is 61.16".
    Keys per column: tok<k>_<col> = id of the k-th token (-1 if the number has fewer tokens),
    pre<k>_<col> = the first k+1 tokens together (a hierarchy: " 1" -> " 1","26" -> ...),
    ntok_<col> = number of tokens. Returns (train_keys, test_keys). Uses no labels."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    from common.data import RAW

    tok = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json"))
    tr = pd.read_csv(RAW / "train.csv", dtype=str, usecols=cols)
    te = pd.read_csv(RAW / "test.csv", dtype=str, usecols=cols)
    both = pd.concat([tr, te], ignore_index=True)
    out = {}
    for c in cols:
        uniq = pd.unique(both[c])
        ids = {v: tok.encode(" " + v).ids for v in uniq}
        out[f"ntok_{c}"] = both[c].map({v: len(t) for v, t in ids.items()}).to_numpy()
        for k in range(n_positions):
            out[f"tok{k}_{c}"] = both[c].map({v: (t[k] if len(t) > k else -1) for v, t in ids.items()}).to_numpy()
            if k >= 1:
                prefix = {v: hash(tuple(t[: k + 1])) for v, t in ids.items()}
                out[f"pre{k}_{c}"] = both[c].map(prefix).to_numpy()
    df = pd.DataFrame(out)
    return df.iloc[: len(tr)].reset_index(drop=True), df.iloc[len(tr):].reset_index(drop=True)

def add_target_encoding_bagged(X_tr, y_tr, X_va, X_test, cols, smoothing=20, n_inner=5, seeds=(0, 1, 2)):
    """add_target_encoding, but each TRAINING row's encoding is averaged over several inner-fold splits
    (one per seed). A single split gives each training row an encoding from one random 80% of the other rows,
    which is noisy for values seen only a few times; averaging splits reduces that noise. Valid/test rows
    already use all training rows, so they are unchanged (identical for every seed)."""
    outs = [add_target_encoding(X_tr, y_tr, X_va, X_test, cols, smoothing, n_inner, seed=s) for s in seeds]
    X_tr_b, X_va_b, X_te_b = outs[0]
    for c in cols:
        X_tr_b[f"te_{c}"] = np.mean([o[0][f"te_{c}"].to_numpy() for o in outs], axis=0)
    return X_tr_b, X_va_b, X_te_b


def _hier_encode(fit, y_fit, apply, chain, prior, smoothing):
    """Encode the nested keys `chain` (coarse -> fine) level by level. Each level is smoothed towards
    the encoding of the level above it (the first level towards the global `prior`). Returns
    {col: encoding of `apply`'s rows}. A key never seen in `fit` gets the level above's encoding."""
    p_fit, p_apply = np.full(len(fit), prior), np.full(len(apply), prior)
    out = {}
    for c in chain:
        g = pd.DataFrame({"v": fit[c].to_numpy(), "y": y_fit, "p": p_fit}).groupby("v").agg(
            s=("y", "sum"), n=("y", "count"), p=("p", "first"))
        enc = (g["s"] + smoothing * g["p"]) / (g["n"] + smoothing)
        e_fit = fit[c].map(enc).to_numpy()
        e_apply = apply[c].map(enc).to_numpy()
        e_apply = np.where(np.isnan(e_apply), p_apply, e_apply)
        out[c], p_fit, p_apply = e_apply, e_fit, e_apply
    return out


def add_target_encoding_hier(X_tr, y_tr, X_va, X_test, chains, smoothing=20, n_inner=5, seed=0):
    """Like add_target_encoding, but for nested keys: `chains` = list of column lists, coarse -> fine
    (e.g. first GPT-2 token -> first 2 tokens -> ... -> exact value). A rare key is pulled towards the
    fraud rate of its parent key instead of the global fraud rate; an unseen key gets its parent's rate.
    Each fine key must sit inside one parent key (true for token prefixes and the exact value).
    Same inner out-of-fold scheme as add_target_encoding, so a training row never sees its own label."""
    X_tr, X_va, X_test = X_tr.copy(), X_va.copy(), X_test.copy()
    y_arr = np.asarray(y_tr)
    prior = y_arr.mean()
    inner = list(StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(X_tr, y_arr))
    for chain in chains:
        te_tr = {c: np.empty(len(X_tr)) for c in chain}
        for itr, iva in inner:
            enc = _hier_encode(X_tr.iloc[itr], y_arr[itr], X_tr.iloc[iva], chain, prior, smoothing)
            for c in chain:
                te_tr[c][iva] = enc[c]
        enc_va = _hier_encode(X_tr, y_arr, X_va, chain, prior, smoothing)
        enc_te = _hier_encode(X_tr, y_arr, X_test, chain, prior, smoothing)
        for c in chain:
            X_tr[f"te_{c}"], X_va[f"te_{c}"], X_test[f"te_{c}"] = te_tr[c], enc_va[c], enc_te[c]
    return X_tr, X_va, X_test


# ---------- generator-aware keys (idea: the rows were written as text by a GPT-2-like model) ----------

CSV_ORDER = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
             "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour",
             "day_of_week", "merchant_risk_score", "prior_disputes", "merchant_category", "card_type", "auth_method",
             "channel", "device_type", "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
             "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]


def raw_tokens():
    """GPT-2 tokens of every raw value as written in the CSV (with a leading space). Returns (n_train, dict
    col -> Series of token lists over train + test). Uses no labels."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    from common.data import RAW

    tok = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json"))
    tr = pd.read_csv(RAW / "train.csv", dtype=str, usecols=CSV_ORDER)
    te = pd.read_csv(RAW / "test.csv", dtype=str, usecols=CSV_ORDER)
    both = pd.concat([tr, te], ignore_index=True)
    out = {}
    for c in CSV_ORDER:
        uniq = pd.unique(both[c])
        out[c] = both[c].map({v: tok.encode(" " + v).tokens for v in uniq})
    return len(tr), both, out


def cross_column_bigrams(pairs, tokens):
    """One key per (a, b) column pair: last GPT-2 token of a's value + first token of b's value, i.e. the
    two tokens the generator wrote around the boundary between the columns (if a comes right before b).
    `tokens` = raw_tokens()[2]. Returns a DataFrame over train + test of integer codes. Uses no labels."""
    out = {}
    for a, b in pairs:
        key = tokens[a].str[-1] + "|" + tokens[b].str[0]
        out[f"bg_{a}__{b}"] = pd.factorize(key)[0].astype(np.int32)
    return pd.DataFrame(out)


POOL2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]  # 2 decimals
POOL1 = ["velocity_score", "merchant_risk_score"]                                               # 1 decimal


def pooled_keys(both, tokens):
    """Keys that mean the same thing in several columns, coded in ONE shared code space per group, so their
    fraud rate can be pooled across the columns: the decimals, the first decimal digit, and the integer's last
    token as GPT-2 writes it. Returns {group: DataFrame (train + test rows x member columns) of codes}."""
    dec = lambda c: both[c].str.split(".").str[1].fillna("")
    lit = lambda c: tokens[c].map(lambda t: t[t.index(".") - 1] if "." in t else t[-1])
    groups = {"dec2": (POOL2, dec), "d1_2": (POOL2, lambda c: dec(c).str[:1]), "lit2": (POOL2, lit),
              "dec1": (POOL1, dec), "lit1": (POOL1, lit)}
    out = {}
    for g, (cols, fn) in groups.items():
        vals = pd.concat([fn(c) for c in cols], ignore_index=True)
        codes = pd.factorize(vals)[0].astype(np.int32).reshape(len(cols), -1).T
        out[g] = pd.DataFrame(codes, columns=[f"pool_{g}_{c}" for c in cols])
    return out


INT_COLS = ["txn_count_last_24h", "card_age_months", "customer_age", "cvv_retry_count", "time_of_day_hour",
            "day_of_week", "prior_disputes"]
# column order of the ORIGINAL dataset (data/original/credit_card_fraud_2026.csv), which the generator learned from
ORIG_ORDER = ["amount_usd", "merchant_category", "card_type", "auth_method", "channel", "device_type",
              "is_foreign_transaction", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
              "card_age_months", "customer_age", "account_balance_usd", "is_new_merchant", "used_vpn",
              "ip_country_mismatch", "billing_shipping_mismatch", "cvv_retry_count", "velocity_score",
              "time_of_day_hour", "day_of_week", "is_ai_generated_scam_attempt", "merchant_risk_score", "prior_disputes"]


def pooled_keys_extra(both, tokens):
    """More pooled groups (same format as pooled_keys): the first GPT-2 token of the 6 floats, the token of the
    7 integer columns, and the number of tokens of the 6 floats, each in one shared code space per group."""
    floats = POOL2 + POOL1
    groups = {"t0f": (floats, lambda c: tokens[c].str[0]),
              "tint": (INT_COLS, lambda c: tokens[c].str[0]),
              "ntokf": (floats, lambda c: tokens[c].str.len().astype(str))}
    out = {}
    for g, (cols, fn) in groups.items():
        vals = pd.concat([fn(c) for c in cols], ignore_index=True)
        codes = pd.factorize(vals)[0].astype(np.int32).reshape(len(cols), -1).T
        out[g] = pd.DataFrame(codes, columns=[f"pool_{g}_{c}" for c in cols])
    return out


def _soft_rates(c_fit, y_fit, c_soft, p_soft, K, prior, smoothing):
    """sum / count per code from labelled rows (y) + soft rows (predicted probability p as a fractional label)."""
    s = np.bincount(c_fit, weights=y_fit, minlength=K) + np.bincount(c_soft, weights=p_soft, minlength=K)
    n = np.bincount(c_fit, minlength=K) + np.bincount(c_soft, minlength=K)
    return s, n


def add_target_encoding_soft(X_tr, y_tr, X_va, X_test, cols, p_test, smoothing=20, n_inner=5, seed=0):
    """add_target_encoding + the TEST rows as extra rows with a SOFT label = the model's predicted probability
    `p_test` (from a model fitted on this fold's training rows only, so no label of the scored fold is used).
    A rare value then gets ~25% more rows behind its fraud rate. Training rows: inner out-of-fold real rows + all
    soft rows; valid rows: all training rows + all soft rows; a test row's own soft label is removed from its
    own encoding. Returns copies with te_<col> columns added, like add_target_encoding."""
    X_tr, X_va, X_test = X_tr.copy(), X_va.copy(), X_test.copy()
    y_arr, p = np.asarray(y_tr, dtype=float), np.asarray(p_test, dtype=float)
    prior, m = y_arr.mean(), smoothing
    inner = list(StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(X_tr, y_arr))
    for c in cols:
        codes = pd.factorize(pd.concat([X_tr[c], X_va[c], X_test[c]], ignore_index=True))[0]
        c_tr, c_va, c_te = np.split(codes, [len(X_tr), len(X_tr) + len(X_va)])
        K = codes.max() + 1
        te_tr = np.empty(len(X_tr))
        for itr, iva in inner:
            s, n = _soft_rates(c_tr[itr], y_arr[itr], c_te, p, K, prior, m)
            te_tr[iva] = ((s + m * prior) / (n + m))[c_tr[iva]]
        s, n = _soft_rates(c_tr, y_arr, c_te, p, K, prior, m)
        X_tr[f"te_{c}"] = te_tr
        X_va[f"te_{c}"] = ((s + m * prior) / (n + m))[c_va]
        X_test[f"te_{c}"] = (s[c_te] - p + m * prior) / (n[c_te] - 1 + m)
    return X_tr, X_va, X_test


def add_pooled_target_encoding_soft(K_tr, y_tr, K_va, K_te, p_test, smoothing=20, n_inner=5, seed=0):
    """add_pooled_target_encoding with the test rows as soft-labelled extra rows (see add_target_encoding_soft).
    Returns (training rows, valid rows, test rows) encodings; a test row's own soft label is removed from the
    column it came from."""
    y_arr, p = np.asarray(y_tr, dtype=float), np.asarray(p_test, dtype=float)
    prior, m = y_arr.mean(), smoothing
    K = int(max(K_tr.max(), K_va.max(), K_te.max())) + 1

    def sums(rows_K, yy):
        s = sum(np.bincount(rows_K[:, j], weights=yy, minlength=K) for j in range(rows_K.shape[1]))
        n = sum(np.bincount(rows_K[:, j], minlength=K) for j in range(rows_K.shape[1]))
        return s, n

    s_soft, n_soft = sums(K_te, p)
    out_tr = np.empty(K_tr.shape, dtype=np.float32)
    for itr, iva in StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(K_tr, y_arr):
        s, n = sums(K_tr[itr], y_arr[itr])
        out_tr[iva] = ((s + s_soft + m * prior) / (n + n_soft + m))[K_tr[iva]]
    s, n = sums(K_tr, y_arr)
    s, n = s + s_soft, n + n_soft
    out_va = ((s + m * prior) / (n + m))[K_va].astype(np.float32)
    out_te = ((s[K_te] - p[:, None] + m * prior) / (n[K_te] - 1 + m)).astype(np.float32)
    return out_tr, out_va, out_te


def add_pooled_target_encoding(K_tr, y_tr, K_others, smoothing=20, n_inner=5, seed=0):
    """Pooled target encoding: K_* are (rows x member columns) arrays of codes in one shared code space. The
    fraud rate of a code is counted over ALL member columns together (a code seen 3 times in amount_usd and 300
    times in the other columns gets a rate from 303 rows). Training rows: inner out-of-fold, as in
    add_target_encoding. Returns (encoded training rows, [encoded rows of each array in K_others])."""
    y_arr = np.asarray(y_tr, dtype=float)
    prior = y_arr.mean()
    ncat = int(max(K_tr.max(), *(k.max() for k in K_others))) + 1

    def rates(K, yy):
        s = sum(np.bincount(K[:, j], weights=yy, minlength=ncat) for j in range(K.shape[1]))
        n = sum(np.bincount(K[:, j], minlength=ncat) for j in range(K.shape[1]))
        return (s + smoothing * prior) / (n + smoothing)

    out_tr = np.empty(K_tr.shape, dtype=np.float32)
    for itr, iva in StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(K_tr, y_arr):
        out_tr[iva] = rates(K_tr[itr], y_arr[itr])[K_tr[iva]]
    r = rates(K_tr, y_arr)
    return out_tr, [r[K].astype(np.float32) for K in K_others]
