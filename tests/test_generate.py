"""Leakage controls #5 and #7: schema match and seed reproducibility."""

import pandas as pd
import pytest

from config import settings
from src.generate import GENERATORS, generate_all, table_path
from src.prepare import clean, split

import importlib.util

needs_sdv = pytest.mark.skipif(
    importlib.util.find_spec("sdv") is None, reason="SDV not installed (core-only image)"
)


@pytest.fixture(scope="module")
def train() -> pd.DataFrame:
    return split(clean(pd.read_csv(settings.paths.fixture))).real_train


@pytest.mark.parametrize(
    "name", [pytest.param(g, marks=needs_sdv) if g != "independent" else g for g in GENERATORS]
)
def test_synthetic_table_matches_real_schema(name, train):
    synth = GENERATORS[name](train, 0)
    assert list(synth.columns) == list(train.columns)
    assert (synth.dtypes.values == train.dtypes.values).all()
    assert len(synth) == len(train)


@pytest.mark.parametrize(
    "name", [pytest.param(g, marks=needs_sdv) if g != "independent" else g for g in GENERATORS]
)
def test_same_seed_same_table_different_seed_different_table(name, train):
    a, b, c = (GENERATORS[name](train, s) for s in (0, 0, 1))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


@needs_sdv
def test_categories_come_from_real_train(train):
    synth = GENERATORS["gaussian_copula"](train, 0)
    for col in settings.columns.categorical:
        assert set(synth[col]) <= set(train[col])


def test_generate_all_writes_files_and_skips_unimplemented(train, tmp_path, capsys):
    paths = generate_all(train, ["independent", "ctgan"], [0, 1], tmp_path)
    assert paths == [table_path("independent", s, tmp_path) for s in (0, 1)]
    assert all(p.exists() for p in paths)
    assert "skip ctgan" in capsys.readouterr().out
