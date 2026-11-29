# House rules for agents (Kaggle Playground S6E11)

The user is learning Kaggle. Explain what you did and why in plain words, and keep the code simple:
add complexity only when an experiment needs it.

Read `README.md` (layout and loop) and `plan.md` (queue, discoveries, closed ideas) before you start.

## Always
- Use the shared folds through `common.data.load_data()`. Never re-split, sort or filter train before loading the folds.
- One experiment = one new numbered file in `experiments/`, run through `common.cv.run_cv`. Change one thing compared to its parent and name the parent in the docstring.
- Never edit or overwrite an experiment that has already run. Make a new number instead.
- After each run, update `results.md` (verdict + learning) and `plan.md` (move the idea to Discoveries or Closed ideas).
- Before trying an idea, check **Closed ideas** in `plan.md`. Only retry one with a new reason, and write that reason down.
- Compare to the parent experiment per fold, not just pooled CV. If a gain is smaller than the fold std, call it "to confirm".

## No leakage
- Anything that uses the target (target encoding, early stopping, tuning) is fitted on the training folds only — never on the fold being scored.
- Test data may be used without labels (e.g. for category lists or unsupervised pretraining). Say so in the docstring.

## Ask the user first
- Before any Kaggle submission (each one uses a daily slot), dataset upload, or anything public.
- Before deleting artifacts or long runs (> ~30 min).

## Kaggle skill
Run the nvidia-kaggle skill scripts with the project root as the working directory, so they load `.env` (`KAGGLE_API_TOKEN`).
