import pytest

from src.stats import mean_ci


def test_mean_ci_contains_mean_and_widens_with_spread():
    m, lo, hi = mean_ci([0.80, 0.82, 0.84, 0.86, 0.88])
    assert m == pytest.approx(0.84)
    assert lo < m < hi
    _, wide_lo, wide_hi = mean_ci([0.6, 0.7, 0.84, 0.98, 1.08])
    assert (hi - lo) < (wide_hi - wide_lo)


def test_mean_ci_edge_cases():
    assert mean_ci([0.5]) == (0.5, 0.5, 0.5)
    assert mean_ci([float("nan"), 0.5]) == (0.5, 0.5, 0.5)


# --------------------------------------------------------------------------- A2
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.stats import (bootstrap_ci, bootstrap_table, cliffs_delta, cliffs_magnitude,
                       compare_candidates, macro_f1, per_seed_values, seed_summary)


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y, p = rng.integers(0, 2, 60), rng.integers(0, 2, 60)
        assert macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro"))
    y = np.zeros(10, int)  # one class only: sklearn gives (1 + 0) / 2
    assert macro_f1(y, y) == pytest.approx(f1_score(y, y, average="macro", zero_division=0))


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    p = np.where(rng.random(200) < 0.85, y, 1 - y)
    a, b = bootstrap_ci(y, p, n_resamples=500), bootstrap_ci(y, p, n_resamples=500)
    assert a == b
    est, lo, hi = a
    assert lo < est < hi and 0 < lo and hi < 1
    perfect = bootstrap_ci(y, y, n_resamples=200)
    assert perfect == pytest.approx((1.0, 1.0, 1.0))


def test_bootstrap_table_parses_model_columns():
    pred = pd.DataFrame({"y_true": [0, 1, 0, 1], "TRTR": [0, 1, 0, 1],
                         "ctgan_seed3": [1, 1, 0, 0]})
    out = bootstrap_table(pred).set_index("model")
    assert out.loc["TRTR", "seed"] == -1 and out.loc["TRTR", "macro_f1"] == 1
    assert out.loc["ctgan_seed3", "train_set"] == "ctgan" and out.loc["ctgan_seed3", "seed"] == 3


def test_cliffs_delta_known_values():
    assert cliffs_delta([5, 6, 7], [1, 2, 3]) == 1
    assert cliffs_delta([1, 2, 3], [5, 6, 7]) == -1
    assert cliffs_delta([2, 2], [2, 2]) == 0
    assert cliffs_delta([1, 3], [2]) == 0
    assert cliffs_magnitude(0.1) == "negligible" and cliffs_magnitude(-0.5) == "large"
    assert cliffs_magnitude(0.3) == "small" and cliffs_magnitude(0.4) == "medium"


def test_seed_summary_and_candidate_comparison():
    fid = pd.DataFrame({
        "generator": ["real_holdout"] + ["gaussian_copula"] * 3 + ["ctgan"] * 3,
        "seed": [-1, 0, 1, 2, 0, 1, 2],
        "quality_score": [0.99, 0.80, 0.82, 0.84, 0.60, 0.61, 0.62],
    })
    values = per_seed_values(fid, None, None)
    assert "real_holdout" not in set(values["generator"])
    summary = seed_summary(values).set_index("generator")
    assert summary.loc["gaussian_copula", "mean"] == pytest.approx(0.82)
    assert summary.loc["gaussian_copula", "n_seeds"] == 3
    comp = compare_candidates(values).iloc[0]
    assert comp["cliffs_delta"] == 1 and comp["magnitude"] == "large"
    assert not comp["ci_overlap"]
