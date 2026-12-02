"""Business-rule functions on hand-made data with known violations (leakage control #6)."""

import pandas as pd
import pytest

from config import settings
from src import fidelity
from src.prepare import clean, split

import importlib.util

needs_sdv = pytest.mark.skipif(
    importlib.util.find_spec("sdv") is None, reason="SDV not installed (core-only image)"
)

C = settings.columns


@pytest.fixture(scope="module")
def train() -> pd.DataFrame:
    return split(clean(pd.read_csv(settings.paths.fixture))).real_train


@pytest.fixture
def broken(train) -> pd.DataFrame:
    """Copy of 4 real rows with one planted violation of each rule."""
    df = train.head(4).copy().reset_index(drop=True)
    df.loc[0, C.target] = 1 - df.loc[0, C.target]                 # (1) stockout rule
    df.loc[1, C.stock] = df.loc[1, C.capacity] + 10               # (2) stock > capacity
    df.loc[1, C.target] = int(df.loc[1, C.demand] > df.loc[1, C.stock])
    df.loc[2, C.humidity] = 95.0                                  # (3) out of range
    df.loc[3, "Product_ID"] = "P_NEVER_SEEN"                      # (4) unseen category
    return df


def test_each_planted_violation_is_counted_once(broken, train):
    rules = fidelity.business_rules(broken, train)
    assert rules["stockout_rule_consistency"] == pytest.approx(0.75)
    assert rules["capacity_violation_rate"] >= 0.25
    assert rules["range_violation_rate"] == pytest.approx(0.25)
    assert rules["unseen_category_rate"] == pytest.approx(0.25)


def test_real_data_against_itself_is_clean(train):
    rules = fidelity.business_rules(train, train)
    assert rules["stockout_rule_consistency"] == 1.0
    assert rules["unseen_category_rate"] == 0.0


@needs_sdv
def test_sdmetrics_scores_are_in_unit_interval(train):
    scores = fidelity.sdmetrics_scores(train.sample(frac=1, random_state=0), train)
    assert all(0 <= v <= 1 for v in scores.values())
    assert scores["quality_score"] > 0.9  # a shuffled copy is near-perfect


def test_synthetic_tables_are_discovered(tmp_path):
    (tmp_path / "independent").mkdir()
    (tmp_path / "independent" / "seed3.csv").write_text("a\n1\n")
    assert fidelity.synthetic_tables(tmp_path) == [
        ("independent", 3, tmp_path / "independent" / "seed3.csv")
    ]
