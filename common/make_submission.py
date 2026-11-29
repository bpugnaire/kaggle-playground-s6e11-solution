"""Turn an experiment's test_preds.npy into a Kaggle submission CSV.

    uv run python -m common.make_submission e001_lgbm_baseline

This only writes submissions/<exp_id>.csv. It does NOT upload anything.
"""

import sys

import numpy as np
import pandas as pd

from common.cv import ARTIFACTS, ROOT
from common.data import ID, RAW, TARGET


def main(exp_id):
    preds = np.load(ARTIFACTS / exp_id / "test_preds.npy")
    sub = pd.read_csv(RAW / "sample_submission.csv")
    assert len(sub) == len(preds), "test_preds length does not match sample_submission"
    sub[TARGET] = preds
    out = ROOT / "submissions" / f"{exp_id}.csv"
    out.parent.mkdir(exist_ok=True)
    sub[[ID, TARGET]].to_csv(out, index=False)
    print(f"wrote {out}")
    print(f'to submit: kaggle competitions submit -c playground-series-s6e11 -f {out} -m "{exp_id}"')


if __name__ == "__main__":
    main(sys.argv[1])
