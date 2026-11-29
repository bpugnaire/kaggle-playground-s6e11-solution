"""e066 - e062 (best pure GLM) with SOFT pseudo-labels inside every target encoding.

Parent: e062 (CV 0.95148). One change: the test rows are counted in every encoding (exact values, parts, tokens,
pairs, pooled tokens; all 3 smoothings) with a soft label = the fraud probability predicted by e062's GLM fitted on
this fold's training rows (pass 1). Pass 2 rebuilds the design with these richer encodings and refits the GLM.
Why: our errors come from rows whose values are rare (few rows behind their encodings, see e053/e054). The 140k
test rows add ~25% rows to every value; their predicted probabilities are calibrated (log-loss model), so a value's
soft fraud rate is not biased towards 0 or 1 the way hard pseudo-labels (e042) are.
No leakage: pass 1 only sees the fold's training labels, the scored fold's rows are never soft-labelled, and a
test row's own soft label is removed from its own encoding (common.features.add_target_encoding_soft).

Run: uv run python -m experiments.e066_glm_soft_pseudo_te
"""

from sklearn.linear_model import LogisticRegression

from common.cv import run_cv
from common.glm_design import glm_design
from experiments import e060_glm_rel_pairs_smooth as e060
from experiments.e062_glm_pooled_tokens import load_features

EXP_ID = "e066_glm_soft_pseudo_te"
DESCRIPTION = "e062 GLM, 2 passes: test rows enter every target encoding with soft labels = pass-1 GLM probabilities"
NEWTON = dict(C=e060.CONFIG["C"], solver="newton-cholesky", tol=e060.CONFIG["tol"], max_iter=e060.CONFIG["max_iter"])


def make_fit_predict(raw, keys, groups):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed):
        A, B, T = glm_design(X_tr, y_tr, X_va, X_test, raw, keys, groups, seed)  # pass 1 = e062
        p_test = LogisticRegression(**NEWTON).fit(A, y_tr).predict_proba(T)[:, 1]
        A, B, T = glm_design(X_tr, y_tr, X_va, X_test, raw, keys, groups, seed, p_test=p_test)  # pass 2
        m = LogisticRegression(**NEWTON).fit(A, y_tr)
        return m.predict_proba(B)[:, 1], m.predict_proba(T)[:, 1]
    return fit_predict


if __name__ == "__main__":
    X, y, X_test, splits, raw, keys, groups = load_features()
    run_cv(EXP_ID, DESCRIPTION, make_fit_predict(raw, keys, groups), X, y, X_test, splits,
           {**e060.CONFIG, "te_keys": keys, "pooled_groups": groups, "soft_pseudo_labels": "test rows, pass-1 GLM"})
