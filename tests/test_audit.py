"""Audit and rule functions on hand-made data with known answers."""

import pandas as pd
import pytest

from config import settings
from src import audit
from src.generate import independent_sample

C = settings.columns


@pytest.fixture
def fake() -> pd.DataFrame:
    return pd.read_csv(settings.paths.fixture)


@pytest.fixture
def known_violations() -> pd.DataFrame:
    """4 rows: row 1 breaks the stockout rule, row 2 has stock > capacity,
    row 3 has temperature and humidity outside the real ranges."""
    return pd.DataFrame(
        {
            C.stock: [100, 100, 300, 50],
            C.capacity: [200, 200, 250, 100],
            C.demand: [150, 150, 10, 10],
            C.target: [1, 0, 0, 0],
            C.temperature: [20.0, 21.0, 22.0, 35.0],
            C.humidity: [40.0, 50.0, 60.0, 90.0],
        }
    )


def test_stockout_rule_flags_exact_violation(known_violations):
    assert audit.stockout_rule_holds(known_violations).tolist() == [True, False, True, True]
    assert audit.stockout_rule_consistency(known_violations) == pytest.approx(0.75)


def test_capacity_and_range_violations(known_violations):
    assert audit.capacity_violation_rate(known_violations) == pytest.approx(0.25)
    rates = audit.range_violation_rates(known_violations)
    assert rates[C.temperature] == pytest.approx(0.25)
    assert rates[C.humidity] == pytest.approx(0.25)


def test_fixture_rule_holds_and_all_columns_mapped(fake):
    s = audit.summary(fake)
    assert s["stockout_rule_consistency"] == 1.0
    assert s["unmapped_columns"] == []
    assert s["missing_values"] == 0


def test_profile_assigns_a_role_to_every_column(fake):
    assert "UNMAPPED" not in audit.profile(fake)["role"].tolist()


def test_independent_sampling_is_seeded_and_keeps_schema(fake):
    a = independent_sample(fake, seed=0)
    b = independent_sample(fake, seed=0)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == list(fake.columns)
    assert (a.dtypes == fake.dtypes).all()
    assert not a.equals(independent_sample(fake, seed=1))


def test_quick_baseline_runs_on_fixture(fake):
    scores = audit.quick_baseline(fake)
    assert len(scores) == 4
    assert scores.iloc[-1] > scores.iloc[0]  # TRTR beats the dummy


def test_load_raw_falls_back_to_fixture_with_label(tmp_path):
    df, source = audit.load_raw(tmp_path / "missing.csv")
    assert "FAKE" in source and len(df) == 50
    with pytest.raises(FileNotFoundError):
        audit.load_raw(tmp_path / "missing.csv", allow_fixture=False)
