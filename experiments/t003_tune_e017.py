"""t003 - tuning job (not an experiment): squeeze XGBoost / LightGBM / CatBoost on e017's features, in two
regimes - SHALLOW trees (depth 1-3, nearly additive models) and DEEP trees (depth 5-10 / many leaves).

Why: the signal looks almost additive (depth 1 ~ depth 3, a logistic regression ties XGBoost), so the
shallow regime is the natural fit. But deep trees make different errors (they model interactions), and
only XGBoost was ever tuned on these features (t002, on e007's older features). Tuning each regime
separately gives 2 strong, different models per family for the stack.

Same rules as t001/t002: only fold 0's TRAINING rows, stratified 80/20 inner split (random_state=0).
Target encodings (5 cols + parts + GPT-2 tokens, as e017) are fitted on the inner-train part only;
early stopping and the score use the inner-validation part. Fold 0's scored rows are never touched.

Usage (Mac): uv run python -m experiments.t003_tune_e017 <xgb|lgbm|cat> <shallow|deep> [minutes] [n_jobs]
On Kaggle (uv run python -m common.kaggle_kernel push experiments/t003_tune_e017.py): one study per GPU,
worker 0 = CatBoost shallow, worker 1 = CatBoost deep (KAGGLE_JOBS), CatBoost on the GPU.
Writes artifacts/t003_tune_e017[_kaggle]/<family>_<regime>_best.json and _trials.csv.
"""

import json
import os
import sys
import time

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.cv import ARTIFACTS
from common.features import add_target_encoding
from common.feature_sets import TE_COLS, load_e017_features

ON_KAGGLE = bool(os.environ.get("S6E11_ON_KAGGLE"))
KAGGLE_PIP = ["catboost==1.2.10"]
KAGGLE_GPU = "NvidiaTeslaT4"
KAGGLE_MERGE = False
KAGGLE_JOBS = [("cat", "shallow", 170), ("cat", "deep", 170)]  # (family, regime, minutes) per GPU worker
OUT = ARTIFACTS / ("t003_tune_e017_kaggle" if ON_KAGGLE else "t003_tune_e017")
LR = {"xgb": 0.05, "lgbm": 0.05, "cat": 0.08}
DEPTH = {"shallow": {"xgb": (1, 3), "lgbm": (1, 3), "cat": (1, 4)},
         "deep": {"xgb": (5, 10), "lgbm": (5, 12), "cat": (6, 10)}}


def inner_data():
    X, y, _, splits, helper = load_e017_features()
    tr0 = splits[0][0]
    X_a, X_b, y_a, y_b = train_test_split(X.iloc[tr0], y.iloc[tr0], test_size=0.2, stratify=y.iloc[tr0], random_state=0)
    X_a, X_b, _ = add_target_encoding(X_a, y_a, X_b, X_b.iloc[:1], TE_COLS + helper, smoothing=20)
    return X_a.drop(columns=helper), y_a, X_b.drop(columns=helper), y_b


def suggest(trial, family, regime):
    lo, hi = DEPTH[regime][family]
    if family == "xgb":
        return {"max_depth": trial.suggest_int("max_depth", lo, hi),
                "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 500, log=True),
                "subsample": trial.suggest_float("subsample", 0.4, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 30, log=True),
                "gamma": trial.suggest_float("gamma", 0, 5),
                "max_bin": trial.suggest_categorical("max_bin", [256, 512])}
    if family == "lgbm":
        depth = trial.suggest_int("max_depth", lo, hi)
        max_leaves = 2 ** depth if regime == "shallow" else min(2 ** depth, 512)
        return {"max_depth": depth,
                "num_leaves": max_leaves if regime == "shallow" else trial.suggest_int("num_leaves", 16, max_leaves, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 3000, log=True),
                "min_sum_hessian_in_leaf": trial.suggest_float("min_sum_hessian_in_leaf", 1e-3, 100, log=True),
                "subsample": trial.suggest_float("subsample", 0.4, 1.0), "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 30, log=True),
                "min_split_gain": trial.suggest_float("min_split_gain", 0, 2),
                "cat_smooth": trial.suggest_float("cat_smooth", 1, 100, log=True),
                "max_bin": trial.suggest_categorical("max_bin", [255, 511])}
    return {"depth": trial.suggest_int("depth", lo, hi),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 50, log=True),
            "random_strength": trial.suggest_float("random_strength", 0, 5),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 3),
            "border_count": trial.suggest_categorical("border_count", [128, 254])}


def fit_score(family, params, X_a, y_a, X_b, y_b, n_jobs):
    """Fit with early stopping on the inner-validation part; return (AUC, best number of trees)."""
    if family == "xgb":
        import xgboost as xgb
        m = xgb.XGBClassifier(**params, n_estimators=20000, learning_rate=LR[family], early_stopping_rounds=200,
                              tree_method="hist", enable_categorical=True, eval_metric="auc", n_jobs=n_jobs, random_state=42)
        m.fit(X_a, y_a, eval_set=[(X_b, y_b)], verbose=False)
        return roc_auc_score(y_b, m.predict_proba(X_b)[:, 1]), int(m.best_iteration) + 1
    if family == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(**params, n_estimators=20000, learning_rate=LR[family], n_jobs=n_jobs, random_state=42,
                               verbose=-1)
        m.fit(X_a, y_a, eval_set=[(X_b, y_b)], eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)])
        return roc_auc_score(y_b, m.predict_proba(X_b)[:, 1]), int(m.best_iteration_)
    from catboost import CatBoostClassifier
    cats = [c for c in X_a.columns if str(X_a[c].dtype) == "category"]
    m = CatBoostClassifier(**params, iterations=20000, learning_rate=LR[family], od_type="Iter", od_wait=200,
                           eval_metric="AUC", use_best_model=True, thread_count=n_jobs, random_seed=42, verbose=False,
                           cat_features=cats, task_type="GPU" if ON_KAGGLE else "CPU")
    m.fit(X_a, y_a, eval_set=(X_b, y_b))
    return roc_auc_score(y_b, m.predict_proba(X_b)[:, 1]), int(m.get_best_iteration()) + 1


if __name__ == "__main__":
    if ON_KAGGLE:
        family, regime, minutes = KAGGLE_JOBS[int(os.environ.get("S6E11_WORKER", 0))]
        n_jobs = 2  # Kaggle's T4 machine has 4 CPUs for 2 workers
    else:
        family, regime = sys.argv[1], sys.argv[2]
        minutes = float(sys.argv[3]) if len(sys.argv) > 3 else 60
        n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else -1
    name = f"{family}_{regime}"
    X_a, y_a, X_b, y_b = inner_data()
    OUT.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    if name == "xgb_shallow":  # first trial = e017's settings (e004), so we know the baseline
        from experiments.e004_xgb_tuned import CONFIG as E004
        study.enqueue_trial({k: E004[k] for k in ["max_depth", "min_child_weight", "subsample", "colsample_bytree",
                                                 "reg_lambda", "reg_alpha", "gamma", "max_bin"]})
    t0 = time.time()

    def objective(trial):
        t = time.time()
        auc, n_trees = fit_score(family, suggest(trial, family, regime), X_a, y_a, X_b, y_b, n_jobs)
        trial.set_user_attr("n_trees", n_trees)
        trial.set_user_attr("seconds", round(time.time() - t))
        return auc

    def log(study, trial):
        d = trial.params.get("max_depth", trial.params.get("depth"))
        print(f"[{name}] trial {trial.number}: AUC {trial.value:.5f} (best {study.best_value:.5f}) depth {d} "
              f"trees {trial.user_attrs['n_trees']} {trial.user_attrs['seconds']}s | {time.time() - t0:.0f}s", flush=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, timeout=minutes * 60, callbacks=[log])
    best = study.best_trial
    result = {"family": family, "regime": regime, "inner_valid_auc": best.value, "params": best.params,
              "learning_rate": LR[family], "n_trees": best.user_attrs["n_trees"], "n_trials": len(study.trials),
              "features": "e017", "tuned_on": "fold 0 training rows, stratified 80/20 inner split (random_state=0)"}
    (OUT / f"{name}_best.json").write_text(json.dumps(result, indent=2))
    study.trials_dataframe().to_csv(OUT / f"{name}_trials.csv", index=False)
    print(f"RESULT {json.dumps(result)}", flush=True)
