"""Utility (RQ2): dummy, TRTR, small-real and TSTR models, all tested on real_holdout.

- One model family: XGBoost, tuned once with 5-fold CV on real_train, same settings everywhere.
- Target: Target (binary stockout). Metric: macro F1. Features: config.columns.model_features.
- Encoders/scalers inside a scikit-learn Pipeline fitted on the training set only.
Output: results/utility.csv, one row per (training set, seed).

Owner: Ali. Schedule: Thu 3 Dec pm (dummy, TRTR); Fri 4 Dec (TSTR, small real).
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("src/utility.py is scheduled for Thu 3 Dec pm (dummy, TRTR); Fri 4 Dec (TSTR, small real) (owner: Ali).")


if __name__ == "__main__":
    main()
