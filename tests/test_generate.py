"""Leakage controls #5 and #7: schema match and seed reproducibility, for all four
generators. CTGAN runs with 5 epochs here; the tests check the code path, not quality."""

import importlib.util

import pandas as pd
import pytest

from config import settings
from src.generate import GENERATORS, REQUIRES, generate_all, smote, table_path
from src.prepare import clean, split

C = settings.columns


def _param(name: str):
    module = REQUIRES.get(name)
    if module is None:
        return name
    missing = importlib.util.find_spec(module) is None
    return pytest.param(name, marks=pytest.mark.skipif(
        missing, reason=f"{module} not installed (core-only image)"))


ALL = [_param(g) for g in GENERATORS]
needs_imblearn = pytest.mark.skipif(importlib.util.find_spec("imblearn") is None,
                                    reason="imbalanced-learn not installed")


@pytest.fixture(autouse=True)
def fast_ctgan(monkeypatch):
    monkeypatch.setattr(settings.generation, "ctgan_epochs", 5)
    monkeypatch.setattr(settings.generation, "ctgan_epochs_fixture", 5)


@pytest.fixture(scope="module")
def train() -> pd.DataFrame:
    return split(clean(pd.read_csv(settings.paths.fixture))).real_train


def test_all_planned_generators_are_implemented():
    assert set(settings.generation.generators) == set(GENERATORS)


@pytest.mark.parametrize("name", ALL)
def test_synthetic_table_matches_real_schema(name, train):
    synth = GENERATORS[name](train, 0)
    assert list(synth.columns) == list(train.columns)
    assert (synth.dtypes.values == train.dtypes.values).all()
    assert len(synth) == len(train)


@pytest.mark.parametrize("name", ALL)
def test_same_seed_same_table_different_seed_different_table(name, train):
    a, b, c = (GENERATORS[name](train, s) for s in (0, 0, 1))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


@pytest.mark.parametrize("name", [_param("gaussian_copula"), _param("ctgan"), _param("smote")])
def test_categories_come_from_real_train(name, train):
    synth = GENERATORS[name](train, 0)
    for col in C.categorical:
        assert set(synth[col]) <= set(train[col])


@needs_imblearn
def test_smote_keeps_class_balance_and_stays_inside_class_ranges(train):
    synth = smote(train, 0)
    assert synth[C.target].value_counts().to_dict() == train[C.target].value_counts().to_dict()
    # Interpolation between same-class neighbours never leaves that class's numeric range.
    for cls, rows in synth.groupby(C.target):
        real = train[train[C.target] == cls]
        for col in C.numeric:
            assert rows[col].between(real[col].min(), real[col].max()).all(), col


@needs_imblearn
def test_smote_rejects_a_class_with_one_row(train):
    one_positive = pd.concat([train[train[C.target] == 0], train[train[C.target] == 1].head(1)])
    with pytest.raises(ValueError, match="at least 2 rows"):
        smote(one_positive, 0)


def test_generate_all_writes_files_and_skips_unknown(train, tmp_path, capsys):
    paths = generate_all(train, ["independent", "vae"], [0, 1], tmp_path)
    assert paths == [table_path("independent", s, tmp_path) for s in (0, 1)]
    assert all(p.exists() for p in paths)
    assert "skip vae" in capsys.readouterr().out
