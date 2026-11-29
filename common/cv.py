"""Run one experiment over the 5 shared folds and record it.

What `run_cv` does for you:
1. trains one model per fold (hold out fold k, train on the other 4);
2. collects the out-of-fold (OOF) predictions -> one honest prediction per train row;
3. averages the 5 fold models' test predictions -> test_preds;
4. saves oof_preds.npy, test_preds.npy and meta.json in artifacts/<exp_id>/;
5. appends one row to results.md.

You only write `fit_predict`, the part that changes between experiments.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
# On Kaggle, common/kaggle_kernel.py points these at /kaggle/working so the outputs get saved.
ARTIFACTS = Path(os.environ.get("S6E11_ARTIFACTS", ROOT / "artifacts"))
RESULTS = ROOT / "results.md"


def _git_state():
    if os.environ.get("S6E11_GIT_COMMIT"):  # set when the code was pushed to Kaggle
        return {"commit": os.environ["S6E11_GIT_COMMIT"], "dirty": os.environ.get("S6E11_GIT_DIRTY") == "1"}

    def git(*args):
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip()

    return {"commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def run_cv(exp_id, description, fit_predict, X, y, X_test, splits, config, seed=42, author="bpugnaire"):
    """Train `fit_predict` on every fold and save the results.

    fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed) -> (valid_preds, test_preds)
        Must return probabilities for X_va and X_test.
        y_va is passed ONLY so you can print diagnostics. Using it for training,
        early stopping or tuning makes the CV score optimistic (a leak).
    """
    out_dir = ARTIFACTS / exp_id
    if (out_dir / "meta.json").exists() and "--force" not in sys.argv:
        raise SystemExit(f"{out_dir} already exists. Use a new exp_id, or pass --force to overwrite.")
    fold_dir = out_dir / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)

    # Parallel mode (Kaggle with 2 GPUs): each worker process gets its own GPU and
    # trains only its share of the folds (worker 0: folds 0,2,4 ; worker 1: folds 1,3).
    # Each fold is saved to folds/fold{k}.npz, then a final "merge" step assembles them.
    worker = int(os.environ.get("S6E11_WORKER", 0))
    n_workers = int(os.environ.get("S6E11_N_WORKERS", 1))
    merge_only = os.environ.get("S6E11_MERGE") == "1"
    tag = f"[{exp_id}{f' gpu{worker}' if n_workers > 1 else ''}]"
    config_json = json.dumps(config, sort_keys=True)

    if not merge_only:
        for k, (tr, va) in enumerate(splits):
            fold_file = fold_dir / f"fold{k}.npz"
            if k % n_workers != worker:
                continue
            if fold_file.exists():
                # Resume after a crash, but only if the config hasn't changed since.
                if str(np.load(fold_file)["config"]) != config_json:
                    raise SystemExit(f"{fold_file} was made with a different config. Delete {fold_dir} and rerun.")
                print(f"{tag} fold {k}: already done, skipping")
                continue
            t0 = time.time()
            p_va, p_te = fit_predict(X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va], X_test, seed)
            auc = roc_auc_score(y.iloc[va], p_va)
            np.savez(fold_file, valid_idx=va, p_va=np.asarray(p_va), p_te=np.asarray(p_te),
                     auc=auc, seconds=time.time() - t0, config=config_json)
            print(f"{tag} fold {k}: AUC {auc:.5f} ({time.time() - t0:.0f}s)", flush=True)
        if n_workers > 1:
            return None  # the merge step assembles the folds once every worker is done

    return _merge(exp_id, description, X, y, X_test, splits, config, seed, author, out_dir, fold_dir)


def _merge(exp_id, description, X, y, X_test, splits, config, seed, author, out_dir, fold_dir):
    """Assemble folds/fold{k}.npz into oof_preds.npy, test_preds.npy and meta.json."""
    missing = [k for k in range(len(splits)) if not (fold_dir / f"fold{k}.npz").exists()]
    if missing:
        raise SystemExit(f"[{exp_id}] can't merge, folds {missing} are missing in {fold_dir}")

    oof = np.full(len(X), np.nan)
    test_preds = np.zeros(len(X_test))
    fold_aucs, fold_seconds = [], []
    for k, (_, va) in enumerate(splits):
        f = np.load(fold_dir / f"fold{k}.npz")
        assert np.array_equal(f["valid_idx"], va), f"fold {k} was saved with different validation rows"
        oof[va] = f["p_va"]
        test_preds += f["p_te"] / len(splits)
        fold_aucs.append(float(f["auc"]))
        fold_seconds.append(float(f["seconds"]))
    start = time.time() - sum(fold_seconds)  # runtime_s below = total compute time over all folds

    assert not np.isnan(oof).any(), "some rows never got an OOF prediction"
    cv = roc_auc_score(y, oof)
    print(f"[{exp_id}] pooled OOF AUC {cv:.5f} | fold mean {np.mean(fold_aucs):.5f} ± {np.std(fold_aucs):.5f}")

    fold_meta = json.loads((ROOT / "fold.meta.json").read_text())
    meta = {
        "exp_id": exp_id,
        "description": description,
        "author": author,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": sys.argv[0],
        "git": _git_state(),
        "seed": seed,
        "config": config,
        "features": list(X.columns),
        "cv_auc_pooled": round(cv, 6),
        "fold_aucs": [round(a, 6) for a in fold_aucs],
        "fold_auc_std": round(float(np.std(fold_aucs)), 6),
        "fold_file_sha256": fold_meta["fold_file_sha256"],
        "runtime_s": round(time.time() - start),
        "public_lb": None,
    }
    meta["fold_seconds"] = [round(s) for s in fold_seconds]
    np.save(out_dir / "oof_preds.npy", oof)
    np.save(out_dir / "test_preds.npy", test_preds)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(fold_dir)  # everything is now in the two .npy files
    _append_result(meta)
    return oof, test_preds, meta


def _append_result(meta):
    if os.environ.get("S6E11_ON_KAGGLE"):  # the row is added locally by `kaggle_kernel pull`
        return
    row = (
        f"| {meta['exp_id']} | {meta['created_at_utc'][:10]} | {meta['description']} "
        f"| {meta['cv_auc_pooled']:.5f} | {meta['fold_auc_std']:.5f} |  | to review |  |\n"
    )
    with RESULTS.open("a") as f:
        f.write(row)
