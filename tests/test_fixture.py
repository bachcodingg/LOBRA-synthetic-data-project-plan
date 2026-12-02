"""The fake fixture must look like the real table so CI exercises real code paths."""

import pandas as pd
import pytest

from config import settings


@pytest.fixture(scope="module")
def fake() -> pd.DataFrame:
    return pd.read_csv(settings.paths.fixture)


def test_fixture_shape_and_columns(fake):
    assert len(fake) == 50
    assert list(fake.columns) == settings.columns.raw_columns


def test_fixture_has_no_missing_values(fake):
    assert not fake.isna().any().any()


def test_fixture_follows_stockout_rule(fake):
    c = settings.columns
    assert (fake[c.target] == (fake[c.demand] > fake[c.stock]).astype(int)).all()


def test_fixture_is_regenerated_deterministically(fake):
    from scripts.make_fixture import make_fixture

    pd.testing.assert_frame_equal(make_fixture(), fake, check_dtype=False)
