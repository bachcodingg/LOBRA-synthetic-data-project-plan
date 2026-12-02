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
