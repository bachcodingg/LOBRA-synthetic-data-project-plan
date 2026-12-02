"""Statistics: mean +- SD over seeds, 95% CIs, bootstrap, Cliff's delta.

Owner: Ali. Schedule: Fri 4 Dec; bootstrap and sensitivity Sat 5 Dec.

Done: mean_ci (t-interval over seeds), needed by the decision rules and the demo site.
To do (Ali):
- Bootstrap: config.statistics.bootstrap_resamples resamples of real_holdout.
- GaussianCopula vs CTGAN: Cliff's delta and CI overlap. No Wilcoxon: with 5 paired
  seeds the smallest two-sided p-value is 0.0625.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy import stats as st

from config import settings


def mean_ci(values: Iterable[float], level: float | None = None) -> tuple[float, float, float]:
    """Mean and two-sided t confidence interval over seeds (NaNs dropped).
    With one value the interval collapses to the value itself."""
    level = settings.statistics.ci_level if level is None else level
    x = np.asarray([v for v in values if v == v], dtype=float)
    if len(x) == 0:
        return (float("nan"),) * 3
    mean = float(x.mean())
    if len(x) == 1:
        return mean, mean, mean
    half = float(st.t.ppf((1 + level) / 2, df=len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return mean, mean - half, mean + half


def main() -> None:
    raise NotImplementedError("Bootstrap and Cliff's delta are scheduled for Fri-Sat (owner: Ali).")


if __name__ == "__main__":
    main()
