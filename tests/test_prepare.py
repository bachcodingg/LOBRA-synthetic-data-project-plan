"""Leakage controls for the split (plan: 'No real_holdout row or ID appears in real_train')."""

import pandas as pd
import pytest

from config import settings
from src.prepare import clean, load_split, save, split

C = settings.columns


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return pd.read_csv(settings.paths.fixture)


@pytest.fixture(scope="module")
def parts(raw):
    return split(clean(raw))


def test_clean_keeps_only_generation_columns(raw):
    df = clean(raw)
    assert list(df.columns) == C.generation_columns
    assert not set(C.dropped) & set(df.columns)
    assert df["hour"].between(0, 23).all()


def test_clean_does_not_need_dropped_columns(raw):
    # Route/Shelf names in config are placeholders: their absence must not break clean()
    assert list(clean(raw.drop(columns=C.no_signal)).columns) == C.generation_columns


def test_clean_reports_missing_required_columns(raw):
    with pytest.raises(KeyError, match=C.demand):
        clean(raw.drop(columns=[C.demand]))


def test_holdout_and_train_are_disjoint_and_complete(raw, parts):
    train, hold = parts.real_train.index, parts.real_holdout.index
    assert not set(train) & set(hold)
    assert len(train) + len(hold) == len(raw)
    # no holdout row or identifier appears in train
    raw_ids = raw["Order_ID"]
    assert not set(raw_ids.loc[hold]) & set(raw_ids.loc[train])


def test_split_sizes_and_stratification(raw, parts):
    assert len(parts.real_holdout) == round(len(raw) * settings.split.holdout_frac)
    assert set(parts.real_small.index) <= set(parts.real_train.index)
    rate = raw[C.target].mean()
    assert parts.real_train[C.target].mean() == pytest.approx(rate, abs=0.05)


def test_split_is_deterministic(raw):
    a, b = split(clean(raw)), split(clean(raw))
    assert a.real_train.index.equals(b.real_train.index)


def test_save_and_load_roundtrip_keeps_dtypes(parts, tmp_path):
    save(parts, tmp_path)
    back = load_split("real_train", tmp_path)
    assert list(back.columns) == C.generation_columns
    assert (back.dtypes.values == parts.real_train.dtypes.values).all()
