"""e053 - e051 (GLM boost) with hierarchical target-encoding priors for the GPT-2 token prefixes.

Parent: e051 (CV 0.95090). One change: how rare keys are smoothed. Before, every target encoding was pulled
towards the global fraud rate (1.7%), so a value seen in 3 rows said almost nothing. Now the token-prefix keys of
each number form a chain, coarse -> fine:  first token -> first 2 tokens -> first 3 -> first 4 -> exact value
(e.g. " 61" -> " 61." -> " 61.16"), and each level is pulled towards its parent's fraud rate instead, which is
estimated from many more rows. A key never seen in the training rows gets its parent's rate (before: 1.7%).
All other encodings (int/dec parts, single token positions, token counts, customer_age) are unchanged.
Same smoothing (20), same inner folds, same GLM + 1000 depth-2 trees as e051.
Why: the quiet-zone work (e038-e042) suggests the remaining errors are rows with weak evidence; better
estimates for rare values target exactly those. Hierarchical TE over digit prefixes was used in S6E9 (2nd).

Run: uv run python -m experiments.e053_xgb_glm_boost_hier_te
"""

import numpy as np

from common.cv import run_cv
from common.feature_sets import TE_COLS, TOKEN_SOURCE_COLS, load_e017_features
from common.features import add_target_encoding, add_target_encoding_hier
from experiments.e049_xgb_glm_boost import glm_logits
from experiments.e051_xgb_glm_boost_fixed import PARAMS

EXP_ID = "e053_xgb_glm_boost_hier_te"
DESCRIPTION = "e051 with hierarchical TE priors: token prefix chains (tok0 -> pre1 -> pre2 -> pre3 -> exact value)"


def make_chains(helper):
    """One chain per tokenised column, coarse -> fine, keeping the keys that exist (useful_keys drops some)."""
    chains = []
    for c in TOKEN_SOURCE_COLS:
        chain = [k for k in (f"tok0_{c}", f"pre1_{c}", f"pre2_{c}", f"pre3_{c}") if k in helper]
        if c in TE_COLS:
            chain.append(c)
        chains.append(chain)
    return chains


def make_fit_predict(helper):
    chains = make_chains(helper)
    in_chains = {k for ch in chains for k in ch}
    flat = [c for c in TE_COLS + helper if c not in in_chains]

    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        import xgboost as xgb
        from sklearn.metrics import roc_auc_score

        X_tr, X_va, X_test = add_target_encoding(X_tr, y_tr, X_va, X_test, flat, smoothing=20)
        X_tr, X_va, X_test = add_target_encoding_hier(X_tr, y_tr, X_va, X_test, chains, smoothing=20)
        X_tr, X_va, X_test = (d.drop(columns=helper) for d in (X_tr, X_va, X_test))
        z_tr, (z_va, z_te) = glm_logits(X_tr, y_tr, [X_va, X_test], seed)
        print(f"  GLM alone on valid: AUC {roc_auc_score(y_va, z_va):.5f}", flush=True)
        model = xgb.XGBClassifier(**PARAMS, random_state=seed).fit(X_tr, y_tr, base_margin=z_tr)
        sig = lambda s: 1 / (1 + np.exp(-s))
        return (sig(model.predict(X_va, base_margin=z_va, output_margin=True)),
                sig(model.predict(X_test, base_margin=z_te, output_margin=True)))
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, helper = load_e017_features()
    print("chains:", make_chains(helper))
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(helper), X, y, X_test, splits,
           {**PARAMS, "features": "e017", "helper_te_cols": helper, "te_chains": make_chains(helper),
            "base_margin": "e031 GLM logit (inner OOF on train)"})
