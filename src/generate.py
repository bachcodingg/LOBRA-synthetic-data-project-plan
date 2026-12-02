"""Generators x seeds -> synthetic tables in data/synthetic/.

Owner: Gia. Schedule: independent sampling + GaussianCopula Thu 3 Dec pm,
CTGAN + SMOTE + 5-seed loop Fri 4 Dec.

Generators (config.generation.generators):
    independent      lower bound: each column drawn separately from real_train
    gaussian_copula  candidate 1 (SDV)
    ctgan            candidate 2 (SDV), start at config.generation.ctgan_epochs
    smote            leaky reference (SMOTENC from imbalanced-learn)
Every synthetic table has the same row count, columns and dtypes as real_train.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def independent_sample(real: pd.DataFrame, seed: int, n: int | None = None) -> pd.DataFrame:
    """Lower-bound generator: sample every column independently from its empirical
    distribution. Keeps column shapes, destroys every link between columns
    (including the stockout rule)."""
    rng = np.random.default_rng(seed)
    n = len(real) if n is None else n
    out = {
        col: real[col].to_numpy()[rng.integers(0, len(real), n)] for col in real.columns
    }
    return pd.DataFrame(out, columns=real.columns).astype(real.dtypes.to_dict())


def main() -> None:
    raise NotImplementedError("Generation loop lands Thu 3 Dec pm (see module docstring).")


if __name__ == "__main__":
    main()
