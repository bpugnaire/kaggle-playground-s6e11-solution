# Plan

Read this before starting an experiment, and update it after. It exists so we (and the agents)
don't re-test ideas we've already ruled out.

## ⏳ In progress (handoff, 2026-11-01 night)

Jobs left running on Kaggle (they keep running and keep their output even when the Mac is off):

| Job | Kaggle kernel | What to do when it's done |
|---|---|---|
| p002 TFM memory probe | https://www.kaggle.com/code/bpugnaire/s6e11-p002-tfm-memory-probe | pull it, read the `RESULT` lines in the log → set `N_CONTEXT` in e002/e003, push them |
| t001 XGB + CatBoost tuning | https://www.kaggle.com/code/bpugnaire/s6e11-t001-tune-gbdt | pull → copy best params into e004 (XGB) / e005 (CatBoost), push them |

```
uv run python -m common.kaggle_kernel status p002_tfm_memory_probe
uv run python -m common.kaggle_kernel pull p002_tfm_memory_probe   # log in kaggle_kernels/p002_.../output/*.log
uv run python -m common.kaggle_kernel pull t001_tune_gbdt          # params in artifacts/t001_tune_gbdt/
```

Local: per-column target-encoding screen → `eda/outputs/04b_te_per_column.txt` (copied there automatically when it finishes).
Then: write the EDA report + recommendations (see Discoveries below for what we have so far).

## How we decide

- **Metric:** pooled OOF ROC-AUC on the shared folds (`fold.npy`, StratifiedKFold 5, seed 2010).
- **Team rule:** CV ↑ and LB ↑ → keep. CV ↑ only → to confirm. LB ↑ only → probably overfitting, don't keep.
- **Watch the LB noise:** the public LB is about 20% of test, so roughly 60k rows and only about 1,000 frauds.
  Gains smaller than about 0.0005 on the public LB are mostly noise. With ~11,700 frauds, CV is much more reliable.
  An improvement is more convincing when it holds on **all 5 folds**, not just the pooled score.
- **One change per experiment.** If you change features and model at the same time, you won't know which one helped.

## Phases

1. **Strong single models** (now): about 3 each. A baseline per model family, then features and tuning.
2. **Ensemble value:** judge a model by what it adds to a logistic-regression stack, not by its own CV.
   Rule of thumb from S6E9: a model is worth having if it's decent and < 0.99 correlated with what we already have.
3. **Advanced:** generative / LLM models (see `research/s6e10/`), pseudo-labels, more agents.

## Split with teammate (ninzai)

- ninzai: generator / noise reverse-engineering + their single models.
- me: _fill in which model families I take, so we don't build the same thing twice_

## Queue (next ideas, most promising first)

- [x] e001 LightGBM baseline on raw features → CV 0.94548
- [x] XGBoost and CatBoost, tuned (t001, Optuna on fold 0's training rows) → e004 XGB 0.94727, e005 CatBoost 0.94629.
      GBDTs are 0.97–0.98 rank-correlated: stacking them gains only ~+0.0001
- [x] Target encoding on tuned XGBoost → e006 (7 cols) 0.94843, e007 (5 cols) 0.94852, both +0.0011 on 5/5 folds vs e009 (CPU control)
- [x] GAM (splines + one-hot + logistic regression) → e008 0.94516, best stacking partner so far (+0.00025 on 5/5 with e007)
- [x] GAM + TE → e010 0.94843 (+0.0033); count encoding → e011 dropped (noise); **number-part TE → e012 0.94979 (+0.0013, 5/5), LB 0.95115**
- [x] Re-tune XGB on TE features (t002: depth 2 wins) → e013 0.95020; lr 0.02 → e014 0.95030 (best single); GAM + part TE → e015 0.94950
- [x] Ensemble check (eda/05_ensemble_check.py, fold-honest LR stack + forward selection): e014 + e015 + e011 = 0.95042, only +0.0001 over e014.
      All our models share the same features now (0.98–0.99 rank-corr), so they no longer add much to each other
- [ ] Next: new *kinds* of signal rather than more models on the same features: more number-part ideas (TE of GPT-2 tokens, part pairs),
      the generative GPT-2 "score each label" model, TFMs on the TE features
- [ ] Original dataset ([Credit Card Fraud Detection 2026](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)):
      add it as extra training rows, or train on it and use its predictions as a feature
- [ ] Treat some numeric columns as categories (e.g. `merchant_risk_score`, `velocity_score`).
      Synthetic data often repeats exact values; in S6E10 "Flight Distance as a route ID" helped
- [ ] TFM baselines on Kaggle GPU (T4). Too slow on the M1 Pro: TabICL ran at 55 rows/s with a 10k context
      (~11 h per 5-fold run, AUC ~0.925 on 20k rows)
  - [x] p001 speed probe (T4): TabICL 25k ctx → 1,737 rows/s, 10.4 GB peak, AUC 0.930 on 20k rows; 100k → OOM
        (default settings: 8 ensemble members × 5k-row chunks with the full KV cache)
  - [x] p002 memory probe: TabICL memory-saving settings on GPU 0 + TabPFN-3.5 on GPU 1, at the same time
  - [x] e002 TabICLv2 (tabicl 2.2.0), 25k context → CV 0.94132, keep for ensemble
  - [ ] e003 TabPFN-3.5 (tabpfn 9.2.0), 100k context (p003: 250k OOMs on a T4). Weights from our private dataset → CV 0.94630; adds only +0.00004 on top of e014+e015
  - later: more context (full 560k needed ~17 GB on a 4090 in S6E10), context with all frauds kept, categorical declarations
- [ ] Generative "score each label" model (S6E10 winner's approach). Community EDA says this data looks LLM-generated (see Discoveries)

## Discoveries (what we learned, and why we think it's true)

- **Our EDA (2026-11-01, scripts in `eda/`, outputs in `eda/outputs/`):**
  - No leak found. No duplicate rows (train/train, train/test, vs original), no signal in id or row order,
    train and test indistinguishable (adversarial AUC 0.501).
  - Competition rows are NOT near-copies of original rows: matching one exact value doesn't make the rest of the row match more than chance.
  - The generator copies exact values from the original column by column (97–100% of values exist in the original).
    Synthetic vs original rows are easy to tell apart (AUC 0.90), mostly via `amount_usd`.
  - Fraud signal is amplified vs the original: e.g. `ip_country_mismatch` 16.5% fraud (orig 7.8%),
    `cvv_retry_count = 2` 41.7% (orig 16.1%), young customers almost never fraud (0.2–0.6% vs ~1.5% in orig).
  - **FE screen (LightGBM e001 settings, 5 folds):** target encoding of exact values (inside each training fold)
    **+0.0014, 5/5 folds**. Mostly `hours_since_last_txn` (+0.00097 alone, 5/5). Count encoding +0.0003 (4/5),
    original value frequency +0.0003 (3/5). Hurt: flag sum, teacher model from original, adding original rows, age as category.

- **GPT-2 tokens of the numbers carry signal (e017, 2026-11-02):** TE of token positions/prefixes (" 12","69",".","35") +0.0004 on 5/5
  on top of integer/decimal parts. Coarser roundings (e016) +0.0002 alone but nothing on top of tokens (e018).
- **Class imbalance (e021–e023):** weighting fraud 5x does nothing (−0.0001). Negative-downsampled bagging (4 bags, all frauds + ¼ of
  non-frauds each, logits averaged) +0.00035 on 5/5 vs e017; the seed-bag control (e023, 4 seeds on all rows) gets +0.00023, so
  downsampling adds +0.00012 (5/5) on top of the averaging, while each bag trains on ~27% of the rows.
- **Number parts carry signal (e012, 2026-11-02):** target-encoding the integer part and the 2 decimal digits of each number separately
  gave +0.0013 on 5/5 folds and LB 0.95115 (rank 64/333). Consistent with a GPT-2-style generator writing numbers piece by piece.
- **⚠️ CV gains since e012 don't show on the public LB (2026-11-02):** e012 0.95115, e014 0.95085, s001 0.95079, e022 0.95109,
  s002 0.95112, s003 0.95120, s004 0.95131 (best, +0.00016 vs e012), although CV rose by up to +0.0011. On 60k-row OOF samples the s002 shortfall happened 0/300 times, e022's 5%.
  These comparisons all use the same public rows, so it is one surprising draw, not three independent ones.
  Checked and ruled out: test pipeline bug (stack ≈ members on test, 0.97–0.998 rank-corr), row-order/batch structure along ids
  (neighbouring rows no more alike than random pairs). Open explanations: (a) unlucky fixed public subset, (b) something in CV
  rewards features that don't transfer to test. Plan: keep deciding by CV, final pair = best-CV stack + an e012-like hedge, ask ninzai.
- **TFM fine-tuning on a T4 (p005/p006, 2026-11-02):** TabICL fine-tuned on a 25k context (max_data_size 5k, 30 epochs, 3 min):
  internal val 0.9099 → 0.9166, but on our 10k fold-0 rows 0.91588 vs 0.91971 pretrained (−0.004). The internal val is only ~2.5k rows
  (~40 frauds), so early stopping chased noise. TabPFN fine-tuning (100k pool, 50k ctx+query per step) ran out of T4 memory after its
  first evaluation. Not closed: would need a bigger GPU or smaller fine-tuning batches, a bigger validation split, lower LR.
- **A plain logistic regression ties our best model (e031, 2026-11-02):** standardised raw + one-hot + logit(TE of 5 cols, parts,
  GPT-2 tokens) = CV 0.95049 vs e022 XGBoost 0.95058 (3/5 folds). The encodings carry almost all the signal; trees add little.
  Naive Bayes (sum of per-column log-odds, no weights) only 0.926: learned weights matter (columns share evidence).
- **RealMLP needs the engineered features (e024 → e026):** raw 0.94211 → with TE/parts/tokens + no label smoothing + 64 epochs 0.94995.
  Ablations (e027–e030): features −0.0062 without (0/5), label smoothing −0.0012 pooled, 32 epochs −0.0002 (noise).
  **RealMLP seed noise ≈ 0.0005** (e030 vs e026), ~8x XGBoost's: compare RealMLP variants over several seeds.
  MPS (Mac GPU) can crash with "command buffer Internal Error"; rerun the fold with S6E11_DEVICE=cpu.
- **Seed check e014 vs e012 (eda/06_seed_check.py, 2026-11-02):** e014 leads by +0.0004 to +0.0006 on all 3 seeds, 14/15 seed-folds.
  Seed noise of one model's CV is only ~0.00006. So the CV lead is not seed luck; yet LB says −0.0003 (≈3% by chance).
  Tuning bias (t002 saw folds 1–4's validation rows) does not explain it fully: on fold 0, whose validation rows t002 never saw,
  e014 still wins on all 3 seeds (+0.0003 to +0.0005). So the LB reversal may just be the unlucky ~3% case.
  Undecided: trust CV (e014) or LB (e012). Build new features on e012 for now (LB-confirmed) and re-check depth 2 vs 3 on the final feature set.
- **First LB check (2026-11-02):** e001 0.94586 and e012 0.95115. LB gap +0.0053 vs CV gap +0.0043, so the LB follows our CV.
- **Target encoding works on tuned XGBoost too (e006/e007, 2026-11-02):** +0.0011 on 5/5 folds. Using 5 or 7 columns makes no difference.
  XGBoost CPU vs GPU results differ only by noise (e009 vs e004: folds go both ways).
- **A GAM is a good ensemble partner (e008):** no interactions, CV 0.94516 (≈ LightGBM), 6 s per fold, and it adds +0.00025 (5/5 folds)
  to e007 in a fold-honest stack. Smooth curves make different mistakes from trees' step functions.
- **The signal is almost all "one column at a time" (2026-11-02).** XGBoost on t001's inner split (fold 0 train, 80/20):
  depth 1 = 0.95053, depth 2 = 0.95131, depth 3 = 0.95114, depth 4 = 0.95098, depth 6 = 0.95034.
  Depth 1 trees can't combine columns (the model is a sum of one curve per column), yet it is only ~0.001 below the best.
  Likely why: the generator reproduces each column's link to `is_fraud` but few real interactions, and with 1.7% fraud
  deep trees spend their capacity on noise. Consequences: per-column features (target encoding) are the promising direction,
  pair interactions less so; try depth 2 when re-tuning; a GAM / logistic regression on binned columns could be a cheap diverse model.
  (Depths 2–4 differ by less than noise on one split.)
- **Community EDA, not yet verified by us** ([discussion 754727](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/754727)):
  - Train and test come from the same distribution (adversarial AUC 0.501), so plain StratifiedKFold CV mirrors test.
  - Strongest signals: `merchant_risk_score`, `velocity_score`, `cvv_retry_count`, merchant category (Gift Cards / Crypto / Gaming),
    `auth_method = No Authentication`. The 6 boolean flags compound (0.7% fraud with none, 84% with four).
  - Data looks LLM-generated: discrete marginals match original^(1/T) with T ≈ 0.70, and GPT-2 tokenizer fingerprints
    in `account_balance_usd`. So the S6E10 generative approach is probably relevant again.
  - Their tests: adding the original rows didn't help (2/5 folds), `customer_age` as a category hurt (5/5 folds). Their LightGBM got 0.94622 on their own folds.
- TFMs: in S6E10, adding engineered features made TabPFN *worse* in 5 out of 5 tries ([discussion 747823](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/747823)). Feed them raw columns first.

- **Error analysis of s003 (eda/07, 2026-11-03):** the stack is well calibrated on every column and every pair of
  columns (continuous cols in 10 bins): 0/276 pairs significant after Bonferroni, single columns chi2/cells 0.2–2.0.
  Closest pair: `is_foreign_transaction` × `ip_country_mismatch` (both True: 914 frauds vs 970 predicted, p 5e-5,
  just above the threshold): looks like the additive part double-counting two correlated flags. Only 134 frauds (1.1%)
  fall in the bottom half of scores; they look like ordinary transactions (cvv 0, PIN, known merchant). A third of
  the top 1% are non-frauds with strong fraud flags. Both look like irreducible label noise, not a missing feature.
  => little interaction signal left; the remaining gap is probably noise in the generator's labels.

- **Quiet-zone experiments (e038–e042, 2026-11-03):** eda/08: frauds in s003's 50–90% band cause 62% of the lost AUC and
  within-band AUC is only 0.57–0.62. Cascade (correct s003 on its quiet rows), rank:pairwise, ratio features and
  isolation-forest scores all failed (0/5 to 2/5 folds, quiet-zone AUC flat or down). Only pseudo-labels helped:
  +0.0002 on 5/5 (e042, to confirm). => quiet frauds are indistinguishable with what we have; extra ROWS help a bit.

- **Shallow vs deep tuning (t003/t004, e043–e046, 2026-11-03):** every "deep" study (XGBoost, LightGBM, CatBoost) chose
  the smallest depth allowed (5 / 5 / 6). All winners use colsample ~0.25 (vs 0.96 before): with many correlated TE
  columns, each tree should see only a few. Only XGBoost shallow (e043, depth 2) kept its gain on the clean fold 0
  (+0.0005, 5/5); the other three gained only on folds 1-4 (the tuning rows) = tuning overfit. GLM: already optimal
  (C 0.03 +0.00008 inner, 10 inner TE folds no help). The stack does not improve (0.95114 → ≤0.95110).

- **CatBoost tuning on GPU (t003 Kaggle):** shallow depth 3, inner 0.95363; deep chose depth 6 (= minimum), 0.95336.

- **GLM boost works (e051, 2026-11-04):** depth-2 XGBoost (e043 settings) starting from the in-fold GLM logit
  (base_margin), fixed 1000 trees: CV 0.95090, +0.00018 vs e043 on 5/5, +0.00037 vs the GLM. Early stopping on a
  10% inner split (e049) was too noisy (one fold kept 2 trees). Best single model; the stack doesn't gain from it.

- **Hierarchical TE priors: real but tiny (e053, 2026-11-04):** each GPT-2 prefix key (first token -> 2 tokens ->
  ... -> exact value) smoothed towards its parent key's fraud rate instead of the global 1.7%
  (`common.features.add_target_encoding_hier`). On e051: +0.00006 on all 4 seeds (seed noise 0.00002), but only
  10/15 seed-folds (fold 4 always down). "To confirm": worth switching on in a final bag/refit only if the stack
  gains from it. => better estimates for rare values are not where the remaining AUC is; classic FE looks done.

- **Single XGBoost reaches 0.9513 (e054-e059, 2026-11-05):** GLM boost chain e051 0.95090 -> e059 0.95131 (5-seed
  bag, +0.00041, above the stack's CV). What mattered: (1) **row counts of every TE key as tree-only inputs**
  (e054, +0.00013, 4/5): the trees learn to discount encodings built on few rows, which the GLM cannot do;
  (2) pair TEs for the GLM only (e056 +0.00005), public tree settings (e057 +0.00004), 2000 trees (e058 +0.00002):
  each "to confirm" alone, +0.00011 together; (3) the 5-seed bag (+0.00017 on 5/5, twice e052's gain).
  Not useful: the public 86-key digit table (e055): our int/dec parts + GPT-2 tokens already cover it.
  Our GLM equals the public one (~0.9505); the gap was in what the trees see.
  Caution on public numbers: goodpjw2008's GLM boost early-stops on the fold it scores (`eval_set` = held-out fold),
  so its CV is slightly optimistic; ours uses fixed tree counts.
  Next: e059 in the stack + full-data refit (common/refit.py), then a public LB check (ask first).

- **A pure GLM is our best single model; GLMs and trees need DIFFERENT features (e060-e063, s006-s009, 2026-11-07):**
  screens eda/12 (GLM), eda/13 (shallow LightGBM), eda/14 (generator features), same folds, one block at a time.
  - GLM (logistic regression on logit(TE)): reliability terms logit(TE) x log(count) +0.00029, 13 pair TEs +0.00024,
    TE at smoothings 5 and 100 next to 20 +0.00012 -> e060 0.95120; + token TEs pooled across columns -> **e062 0.95148**
    (e031 0.95049 -> +0.00099, 5/5). A linear model can't learn trust or interactions: we hand them over as columns.
  - Shallow LightGBM: row counts +0.00026, digit keys +0.00010 -> e061 0.95099; + pooled -> e063 0.95109.
    Pairs, extra smoothings, TE of all raw columns HURT the trees (they build pairs / trust from counts themselves).
  - Pooled token encodings (one fraud rate per decimal string / first decimal / integer's last GPT-2 token, counted
    over all columns that write numbers alike) help both: the only generator-aware idea that worked.
  - Column order: bigrams of the tokens around adjacent CSV columns = random column pairs (both ~0 / negative):
    no evidence that generation order carries extra signal (weakens the case for a row-level LM, doesn't kill it).
  - Different feature views -> less correlated models (e060 vs e061 rank-corr 0.978) -> the stack finally gains:
    **s008 = e059 + e062 + e063: CV 0.95189** (+0.00067 vs s005, 5/5). The 16 old members add nothing (s009).
  - LightGBM gain importance (e061 features): cvv_retry_count, merchant_risk_score, velocity_score = 48% of the gain;
    8 columns <= 0.4% each (txn count, card age, hour, weekday, card type, device, channel, prior disputes).
  - Pair selection checked: megayak's 13 pairs were chosen on ALL labels. Re-selecting 13 pairs inside each fold
    (G-test vs the additive guess, training rows only; eda/12 rel_foldpairs13) gives +0.00048 (5/5) instead of
    +0.00055: at most ~0.00007 selection bias, so honest e062 ~ 0.9514. The top 8 pairs are the same in every fold
    (foreign x IP mismatch, category x risk, txn count x velocity, hours x velocity, amount x risk, amount x category,
    channel x billing mismatch, age x risk).
  - Practical: GLM fits with newton-cholesky on > ~400 correlated dense inputs can take hours (log-count block,
    6 smoothings + digit keys); the 276-pair cache + counts need ~2.5 GB, load them only when needed (Mac swapped).
  Next: refits (common/refit.py) for e059/e062/e063 -> s008 refit -> public LB (ask first).

- **Stack reaches 0.952 through diversity, not a better single model (e064-e066, s010-s014, 2026-11-08):**
  - Generator screen round 2 (eda/14): bigrams in the ORIGINAL dataset's column order = CSV order = random pairs
    (GLM -0.00005, LightGBM -0.00047): column order carries nothing in either order (the generator probably
    shuffles columns per row, GReaT-style). Extra pooled groups (first token of the floats, integer-column tokens,
    token counts): ~0. The only generator pattern we exploit is how decimals and the last integer token are written.
  - e064 GLM boost on the e062 GLM: best single model (0.95156) but rank-corr 0.995 with e062 -> adds +0.00001.
    e065 RealMLP on the best features: 0.95048 (+0.0005 vs old RealMLP), adds nothing.
  - e066 soft pseudo-labels in every encoding: WORSE alone (-0.00011) but the most different member (0.967 rank-corr)
    and the stack's top weight. Members that use the test rows (e066, e042) bring the diversity the stack needed.
  - **s013 = e062 + e063 + e064 + e066 + CatBoost e035 + pseudo-label XGB e042: CV 0.95204, +0.00015 vs s008 (5/5).**
    Caveat: picked among 7 stack configurations on the same OOF; +0.00015 on 5/5 is above that selection noise.
  - **s013r (full-data refits) public LB 0.95178** (2026-11-10), best so far: +0.00016 vs s005r for +0.00082 CV.
    Same story as since e012: the LB follows CV in direction but much less in size (one public draw, noisy).
  Next ideas: final pair = s013r + a CV-different hedge (e.g. s005r or s008 refit); ask ninzai.
  - **Honesty checks (eda/15, 2026-11-10):** nested stack selection (pick among s006-s014 inside 4 folds, score the
    5th) = 0.95203 vs 0.95204 reported: selection optimism only 0.000016, s013's CV is trustworthy. Bootstrap on
    60k-row OOF subsets (public-LB size): s013 - s005 = +0.00081 +- 0.00037; P(gain <= the LB's +0.00016) = 3%.
    Same ~3% as e014 vs e012 earlier: all submissions share ONE public subset, which seems unfavourable to our
    gains (adversarial AUC 0.501 argues against a real train/test shift). Consequence: keep deciding by CV; the
    public LB may need ~+0.0005 true gain over s013 to show 0.952; the private LB should follow CV better.
  - **Seed bags and a soft-PL tree member (e067-e069, s015-s017, 2026-11-10): stack plateau at ~0.9521.**
    5-seed LightGBM bag +0.00027 (5/5), GLM boost tree-bag +0.00011 (5/5): clear single-model gains, but the stack
    only moves +0.00002/+0.00003 (seed noise already averaged out by 6 members). Soft pseudo-labels for LightGBM
    (e069): -0.00021 alone and no stack gain (0.990 rank-corr with e063, not different enough).
    => the stack needs a member with genuinely NEW information; more variants of our encodings won't do it.
    The remaining big candidate is a generative model of the rows (GPU; ninzai's side).

- **Pure XGBoost and CatBoost on the best features (e070-e074, s018-s019, 2026-11-16):**
  - XGBoost (e043 settings) on e063's inputs: 0.95104 (+0.00032, 5/5) = LightGBM; 5-seed bag e072 0.95121. On e017
    features XGBoost had been our best tree model; LightGBM only led because it alone had the new features.
  - CatBoost on the same inputs: 0.95042 (= e048), 0.0006 behind XGBoost on 5/5. Not under-trained (3k/6k/9k trees:
    0.94668 / 0.94711 / 0.94696 on fold 0; e074 with 9k trees 0.95030). Its symmetric trees just fit our encodings
    less well.
  - CatBoost with its OWN ordered target statistics instead of our TE (e073): 0.94785 (-0.0026). The most different
    member ever (0.937 rank-corr with e066) but no stack gain: different by being wrong.
  - Stack: still ~0.9521 (s018/s019). Same-feature members are redundant whatever the algorithm (XGBoost bag 0.02
    weight next to the LightGBM bag); a member must bring NEW information and be nearly as accurate.

- **Full-data refit helps on the LB (s005 vs s005r, 2026-11-04):** identical stack and CV (0.95122); test from
  5-fold averages LB 0.95132, from full-data refits (10 members, encodings from all 700k rows) LB 0.95162 (+0.0003).
  CV cannot see this. Final submissions should use refit test predictions.

## Closed ideas (tested, didn't work — don't retry without a new reason)

| Idea | Exp | Why it's closed |
|---|---|---|
| Count encoding (train+test+original) | e011 | +0.00008 on top of TE (3/5 folds), noise. In the screen +0.0003 without TE: TE already carries it |
| TE of distance_from_home_km and velocity_score | e006 vs e007 | dropping them changes nothing (3/5 folds) |
| `customer_age` as a category | FE screen | −0.001, 0/5 folds |
| Teacher model trained on the original data | FE screen | −0.0004, 0/5 folds |
| Original rows as extra training data | FE screen | −0.0002, 2/5 folds (community saw the same) |
| Flag sums / risk sums | FE screen | −0.0003, 2/5 folds: trees already add flags up |
| Rounding TE on top of GPT-2 token TE | e018 | −0.0001 vs e017 (2/5): both group nearby values |
| XGBoost categorical copies of numeric columns | e019 | −0.021 (0/5): XGBoost category partitions overfit on 49–4,365 values. Untested with LightGBM/CatBoost |
| scale_pos_weight=5 | e021 | −0.0001 (1/5): weighting doesn't change AUC rankings |
| XGBoost on top of the GAM logit (base_margin) | e020 | −0.0003 (1/5) with e004's 1100 trees; maybe retry with fewer trees / re-tuned |
| TabICL with 100k+ context | p002 | needs memory-saving modes that are 40–60x slower, no AUC gain on the probe |
| Sparse one-hot of every value / token key in the LR (S6E9 GLM style) | e037, p007–p009 | Same CV as e031/e033 (±0.00003), rank-corr 0.9996: logit(TE) already gives the per-value evidence. A shared C fails; needs its own penalty (scale 0.1) |
| Cascade / specialist on s003's quiet rows (vertical stacking) | e038 | −0.0007 (0/5), worse inside the quiet zone: learns noise |
| XGBoost rank:pairwise objective | e039 | −0.0009 (0/5), 15x slower |
| Ratio / value-vs-group features (amount/balance, amount vs category…) | e040 | −0.00002 (2/5) |
| Isolation-forest outlier scores (all cols, and without loud flags) | e041 | −0.0002 (2/5) |
| Downsampled bagging on top of the tuned shallow XGBoost | e047 | −0.00006 (1/5) vs e043: tuning's row/column subsampling already does the job |
| Seed-bagged target encodings (3 inner-fold seeds) | e050 | −0.00008 (2/5) vs e043 |
| Public 86-key digit table (TE of all 24 columns, int(x/10), int(10x), leading digits) | e055 | −0.00001 (2/5) vs e054: parts + GPT-2 tokens already carry it |
| Splines on each TE logit (GLM) | eda/12 | −0.00066 (0/5 or 1/5): too flexible, learns noise |
| All 276 column-pair TEs | eda/12, eda/13 | GLM −0.00047, LightGBM −0.00125 (0/5): many weak pairs = noise. 13 chosen pairs help the GLM only |
| Count-bin x logit(TE) in the GLM (4 bins) | eda/12 | −0.00021 vs linear reliability term: 4x the columns, overfits |
| 6 extra TE smoothings (2…1000) in the GLM | eda/12 | worse than 2 extra (5, 100): 0.95108 vs 0.95122 |
| Pair TEs / extra smoothings / TE of all raw cols for trees | eda/13 | −0.00041 / −0.00005 / −0.00011: trees build these themselves |
| Cross-column token bigrams (adjacent CSV columns) | eda/14 | GLM −0.00004, LightGBM −0.00048, same as random column pairs: column order adds nothing visible |
| 5-seed average of the GLM (inner TE seeds) | eda/12 | +0.00003: the GLM is already stable |
| Cross-column bigrams in the original dataset's column order | eda/14 round 2 | GLM -0.00005, LightGBM -0.00047 = random pairs: no column-order signal in either order |
| More pooled groups (first token of floats, integer-column tokens, token count) | eda/14 round 2 | GLM -0.00001, LightGBM -0.00003; nothing on top of pooled decimals either |
| Soft pseudo-labels in the encodings, as a single model | e066 | -0.00011 vs e062 (1/5). Keep it only as a stack member (top weight, most diverse) |
| Soft pseudo-labels for LightGBM | e069 | -0.00021 vs e063 (1/5), no stack gain: 0.990 rank-corr with e063 |
| CatBoost's own ordered target statistics instead of our TE | e073 | -0.0026 vs e071 (0/5), no stack gain |
| More CatBoost trees (3x) | e074 | -0.00012 vs e071 (2/5): not under-trained |
