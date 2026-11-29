# Kaggle Playground S6E11 — Credit card fraud (`is_fraud`, ROC-AUC)

## Final results

5-fold CV on shared folds (`fold.npy`), public LB = ~20% of the test set.

| Model | What it is | CV | Public LB |
|---|---|---|---|
| **s013r** (final) | non-negative LR stack of 6 models, full-data refits | **0.95204** | **0.95178** |
| s005r (final hedge) | older 16-model stack, full-data refits | 0.95122 | 0.95162 |
| e068 | best single model: logistic regression + depth-2 XGBoost trees correcting it (5 tree seeds) | 0.95167 | – |
| e062 | best pure logistic regression (no trees) | 0.95148 | – |

What mattered most (details in `results.md` and `plan.md`):
- **Target encoding of the numbers as the generator wrote them**: exact values, integer/decimal parts and GPT-2
  tokens of each number, fitted inside each fold.
- **Row counts next to every encoding** (how many rows the fraud rate rests on) and **token encodings pooled across
  columns** (decimals written the same way in every column).
- **Giving each model family the features it can't build itself**: pair encodings, several smoothings and
  "reliability" terms for the logistic regression; counts and digit keys for the trees.
- **Diversity in the stack**: members that use the test rows (soft / hard pseudo-labels) mattered more than more
  seeds or more of the same models.

## Layout

```
data/raw/              train.csv, test.csv, sample_submission.csv   (git-ignored)
fold.npy, load_folds.py  shared 5 folds from our teammate — never change these
common/
  data.py              load_data() -> train, test, splits ; basic_features()
  cv.py                run_cv(): trains 5 folds, saves predictions, logs to results.md
  make_submission.py   test_preds.npy -> submissions/<exp>.csv
experiments/
  e001_lgbm_baseline.py   one file per experiment, numbered, never edited after it runs
artifacts/<exp_id>/    oof_preds.npy, test_preds.npy (git-ignored), meta.json (in git)
plan.md                what we'll try next, what we learned, closed ideas
results.md             one row per experiment (auto-appended)
research/              (not included in this public copy: notes on other people's public notebooks)
```

## The loop

1. Pick an idea from `plan.md`. Check it isn't already in **Closed ideas**.
2. Copy the closest experiment to a new number: `cp experiments/e001_lgbm_baseline.py experiments/e002_xxx.py`.
   Write the hypothesis in the docstring and change **one thing**.
3. Run it: `uv run python -m experiments.e002_xxx`
4. Look at the new row in `results.md`. Compare it with the experiment you started from, fold by fold
   (`artifacts/<exp>/meta.json` has the per-fold AUCs).
5. Optional: submit it (`uv run python -m common.make_submission e002_xxx`, then the printed `kaggle` command).
   Put the public LB in `results.md` and in `meta.json` (`public_lb`).
6. Write the verdict and what you learned in `results.md`. Move the idea in `plan.md` to
   Discoveries or Closed ideas.

## Running on a Kaggle GPU (for TFMs and neural nets)

```
uv run python -m common.kaggle_kernel push experiments/e002_tabicl_baseline.py   # send it
uv run python -m common.kaggle_kernel status e002_tabicl_baseline                # RUNNING / COMPLETE / ERROR
uv run python -m common.kaggle_kernel pull e002_tabicl_baseline                  # bring artifacts + results row back
```

- The experiment file is the same as a local one. Settings for Kaggle go at the top of the file
  (`KAGGLE_PIP`, `KAGGLE_SECRETS`, `KAGGLE_GPU`).
- **Both T4s are used:** the runner starts one process per GPU, and each trains different folds
  (GPU 0: folds 0, 2, 4 ; GPU 1: folds 1, 3), then merges. About 3 folds of time instead of 5.
- Commit before pushing, so `meta.json` records which code produced the run.
- Secrets (e.g. `TABPFN_TOKEN`) live in Kaggle, not in the code: open the kernel once on kaggle.com,
  go to **Add-ons → Secrets**, and attach the secret. Later pushes keep it.
- Files names starting with `p` (probes) only measure things like speed. They don't call `run_cv` or write results.

## Sharing with the teammate

What we exchange for each experiment is `artifacts/<exp_id>/` (`oof_preds.npy` + `test_preds.npy` + `meta.json`).
Since we both use `fold.npy`, any of our models can go in the same stack. `meta.json` records `fold_file_sha256`,
so you can check a file was made on the right folds.
