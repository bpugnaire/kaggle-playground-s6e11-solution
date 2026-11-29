"""t001 - tuning job (not an experiment): Optuna search for XGBoost and CatBoost settings.

How we avoid fooling ourselves:
- Tuning uses ONLY fold 0's training rows, split 80/20 into an inner train / inner
  validation set. Early stopping and the Optuna score use the inner validation set.
  None of the 5 shared validation folds are scored during tuning.
  (Caveat: folds 1-4's validation rows are inside fold 0's training rows, so the later
  CV is very slightly optimistic. This is the usual trade-off, and it's small.)
- The best settings are then copied into e004/e005, which run the normal 5-fold CV.

On Kaggle with 2 GPUs: XGBoost tunes on GPU 0 and CatBoost on GPU 1 at the same time.
Writes artifacts/t001_tune_gbdt/{xgb,catboost}_best_params.json and the full trial table.

Run: uv run python -m common.kaggle_kernel push experiments/t001_tune_gbdt.py
"""

import json
import os
import time

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.cv import ARTIFACTS
from common.data import basic_features, load_data

KAGGLE_PIP = ["xgboost==3.4.1", "catboost==1.2.10", "optuna==5.0.0"]
KAGGLE_GPU = "NvidiaTeslaT4"
KAGGLE_MERGE = False

TIME_BUDGET_S = 100 * 60  # per model
LEARNING_RATE = 0.05      # fixed while tuning; the tree count comes from early stopping
OUT = ARTIFACTS / "t001_tune_gbdt"


def xgb_objective(trial, X_tr, y_tr, X_va, y_va, gpu):
    import xgboost as xgb

    params = {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 300, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512]),
    }
    model = xgb.XGBClassifier(
        **params, n_estimators=5000, learning_rate=LEARNING_RATE, early_stopping_rounds=200,
        tree_method="hist", device="cuda" if gpu else "cpu", enable_categorical=True,
        eval_metric="auc", random_state=42,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    trial.set_user_attr("best_iteration", int(model.best_iteration))
    return roc_auc_score(y_va, model.predict_proba(X_va)[:, 1])


def cat_objective(trial, X_tr, y_tr, X_va, y_va, gpu):
    from catboost import CatBoostClassifier

    params = {
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 50, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.01, 10, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 2),
        "border_count": trial.suggest_categorical("border_count", [128, 254]),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 300, log=True),
    }
    cat_cols = [c for c in X_tr.columns if str(X_tr[c].dtype) == "category"]
    model = CatBoostClassifier(
        **params, iterations=8000, learning_rate=LEARNING_RATE, od_type="Iter", od_wait=300,
        eval_metric="AUC", task_type="GPU" if gpu else "CPU", random_seed=42, verbose=False,
        cat_features=cat_cols,
    )
    model.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
    trial.set_user_attr("best_iteration", int(model.get_best_iteration()))
    return roc_auc_score(y_va, model.predict_proba(X_va)[:, 1])


if __name__ == "__main__":
    worker = int(os.environ.get("S6E11_WORKER", 0))
    n_workers = int(os.environ.get("S6E11_N_WORKERS", 1))
    on_gpu = bool(os.environ.get("S6E11_ON_KAGGLE"))
    models = {"xgb": xgb_objective, "catboost": cat_objective}
    todo = list(models) if n_workers == 1 else [list(models)[worker]]

    train, test, splits = load_data()
    X, y, _ = basic_features(train, test)
    tr0, _ = splits[0]
    X_tr, X_va, y_tr, y_va = train_test_split(X.iloc[tr0], y.iloc[tr0], test_size=0.2, stratify=y.iloc[tr0], random_state=0)
    OUT.mkdir(parents=True, exist_ok=True)

    for name in todo:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        t0 = time.time()

        def log(study, trial, name=name):
            print(f"[{name}] trial {trial.number}: AUC {trial.value:.5f} (best {study.best_value:.5f}) "
                  f"iters {trial.user_attrs.get('best_iteration')} | {time.time() - t0:.0f}s", flush=True)

        study.optimize(lambda t: models[name](t, X_tr, y_tr, X_va, y_va, on_gpu), timeout=TIME_BUDGET_S, callbacks=[log])
        best = study.best_trial
        result = {
            "model": name,
            "inner_valid_auc": best.value,
            "params": best.params,
            "learning_rate": LEARNING_RATE,
            "best_iteration": best.user_attrs["best_iteration"],
            "n_trials": len(study.trials),
            "tuned_on": "fold 0 training rows, stratified 80/20 inner split (random_state=0)",
        }
        (OUT / f"{name}_best_params.json").write_text(json.dumps(result, indent=2))
        study.trials_dataframe().to_csv(OUT / f"{name}_trials.csv", index=False)
        print(f"RESULT {name}: {json.dumps(result)}", flush=True)
