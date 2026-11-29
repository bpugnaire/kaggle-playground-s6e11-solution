"""e030 - e026 with seed 7 instead of 42.

Parent: e026 (RealMLP on e017 features, no label smoothing, 64 epochs; CV 0.94995).
Seed check of e026: how much RealMLP's CV moves from randomness alone. Ablation gaps smaller than this are noise.
Everything else as e026 (common/models.py make_realmlp_fit_predict).

Run: uv run python -m experiments.e030_realmlp_tok_seed7
"""

from common.cv import run_cv
from common.data import basic_features, load_data  # noqa: F401
from common.models import make_realmlp_fit_predict
from experiments.e007_xgb_te5 import TE_COLS  # noqa: F401
from experiments.e019_xgb_tok_catcopies import load_e017_features  # noqa: F401

EXP_ID = "e030_realmlp_tok_seed7"
DESCRIPTION = "e026 with seed 7 instead of 42"
E026_PARAMS = {"n_epochs": 64, "batch_size": 2048, "use_ls": False, "val_metric_name": "1-auc_ovr"}
PARAMS = dict(E026_PARAMS)
SEED = 7
CONFIG = {"package": "pytabkit==1.8.0", "model": "RealMLP_TD_Classifier", **PARAMS, "features": "tok"}

if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    fp = make_realmlp_fit_predict(PARAMS, TE_COLS + helper, helper)
    run_cv(EXP_ID, DESCRIPTION, fp, X, y, X_test, splits, CONFIG, seed=SEED)
