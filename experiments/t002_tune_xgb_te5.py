"""t002 - tuning job (not an experiment): re-tune XGBoost on e007's features (raw + TE of 5 cols).

Why again: t001 tuned on raw features. Target encoding changes what the trees need to do, and
t001's best depth (3) sat at the edge of its search range, while a quick scan showed depth 2
competitive (plan.md). So the range now starts at depth 2.

Same rules as t001: only fold 0's training rows, 80/20 inner split (random_state=0). The target
encoding is fitted on the inner-train part only (with its own inner folds), early stopping and
the score use the inner-validation part. First trial = e004's settings, so we know the baseline.
Runs on the Mac CPU (~8 s per model).

Writes artifacts/t002_tune_xgb_te5/xgb_best_params.json and xgb_trials.csv.
Run: uv run python -m experiments.t002_tune_xgb_te5
"""

import json
import time

import optuna
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.cv import ARTIFACTS
from common.data import basic_features, load_data
from common.features import add_target_encoding
from experiments.e004_xgb_tuned import CONFIG as E004
from experiments.e007_xgb_te5 import TE_COLS

TIME_BUDGET_S = 35 * 60
LEARNING_RATE = 0.05
OUT = ARTIFACTS / "t002_tune_xgb_te5"
SPACE_KEYS = ["max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "gamma", "max_bin"]


def objective(trial, X_a, y_a, X_b, y_b):
    params = {
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 300, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512]),
    }
    model = xgb.XGBClassifier(**params, n_estimators=10000, learning_rate=LEARNING_RATE, early_stopping_rounds=200,
                              tree_method="hist", enable_categorical=True, eval_metric="auc", n_jobs=-1, random_state=42)
    model.fit(X_a, y_a, eval_set=[(X_b, y_b)], verbose=False)
    trial.set_user_attr("best_iteration", int(model.best_iteration))
    return roc_auc_score(y_b, model.predict_proba(X_b)[:, 1])


if __name__ == "__main__":
    train, test, splits = load_data()
    X, y, _ = basic_features(train, test)
    tr0, _ = splits[0]
    X_a, X_b, y_a, y_b = train_test_split(X.iloc[tr0], y.iloc[tr0], test_size=0.2, stratify=y.iloc[tr0], random_state=0)
    X_a, X_b, _ = add_target_encoding(X_a, y_a, X_b, X_b.iloc[:1], TE_COLS, smoothing=20)
    OUT.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial({k: E004[k] for k in SPACE_KEYS})
    t0 = time.time()

    def log(study, trial):
        print(f"[xgb] trial {trial.number}: AUC {trial.value:.5f} (best {study.best_value:.5f}) depth {trial.params['max_depth']} "
              f"iters {trial.user_attrs.get('best_iteration')} | {time.time() - t0:.0f}s", flush=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(lambda t: objective(t, X_a, y_a, X_b, y_b), timeout=TIME_BUDGET_S, callbacks=[log])
    best = study.best_trial
    result = {"model": "xgb", "features": "raw + TE of " + ", ".join(TE_COLS), "inner_valid_auc": best.value,
              "e004_settings_auc": study.trials[0].value, "params": best.params, "learning_rate": LEARNING_RATE,
              "best_iteration": best.user_attrs["best_iteration"], "n_trials": len(study.trials),
              "tuned_on": "fold 0 training rows, stratified 80/20 inner split (random_state=0)"}
    (OUT / "xgb_best_params.json").write_text(json.dumps(result, indent=2))
    study.trials_dataframe().to_csv(OUT / "xgb_trials.csv", index=False)
    print(f"RESULT {json.dumps(result)}", flush=True)
