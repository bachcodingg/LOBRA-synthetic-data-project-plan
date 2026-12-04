"""Report figures M3: built from real_train and one synthetic table; only binned shares
and correlations reach the figure, never rows."""

import pandas as pd
import pytest

from config import settings
from src.generate import independent_sample
from src.prepare import clean, split
from src.report import best_candidate, build_figures

C = settings.columns


@pytest.fixture(scope="module")
def tables():
    train = split(clean(pd.read_csv(settings.paths.fixture))).real_train
    return train, independent_sample(train, 0)


def test_best_candidate_ignores_baseline_and_reference():
    fid = pd.DataFrame({
        "generator": ["real_holdout", "independent", "gaussian_copula", "gaussian_copula",
                      "ctgan", "ctgan", "smote"],
        "quality_score": [0.99, 0.95, 0.70, 0.74, 0.80, 0.82, 0.97],
    })
    assert best_candidate(fid) == "ctgan"
    with pytest.raises(ValueError):
        best_candidate(fid[fid["generator"] == "independent"])


def test_three_figures_with_real_and_synthetic_series(tables):
    real, synth = tables
    figs = build_figures(real, synth, "gaussian_copula")
    assert set(figs) == {"fidelity_numeric_stock", "fidelity_categorical_warehouse",
                         "fidelity_correlations"}
    for name in ["fidelity_numeric_stock", "fidelity_categorical_warehouse"]:
        names = [t.name for t in figs[name].data]
        assert names == ["Real (train)", "GaussianCopula"]
        for trace in figs[name].data:  # shares of rows, so each series sums to 100%
            assert sum(trace.y) == pytest.approx(100)
    heat = figs["fidelity_correlations"].data
    assert len(heat) == 2 and all(t.zmin == -1 and t.zmax == 1 for t in heat)


def test_figures_contain_no_raw_rows(tables):
    real, synth = tables
    figs = build_figures(real, synth, "ctgan")
    stock = figs["fidelity_numeric_stock"].data[0]
    assert len(stock.y) == 12 < len(real)  # 12 bins, not one point per row
