"""The config encodes the plan's fixed decisions; these tests stop silent drift."""

from config import Threshold, settings

import pytest


def test_generation_table_has_13_columns_in_plan_order():
    assert settings.columns.generation_columns == [
        "Warehouse_ID", "Section_ID", "Product_ID", "hour",
        "Current_Stock_Level", "Stock_Capacity", "Temperature_C", "Humidity_%",
        "Order_Quantity", "Order_Fulfillment_Time_sec", "Transport_Delay_sec",
        "Actual_Demand", "Target",
    ]


def test_raw_table_has_18_unique_columns():
    raw = settings.columns.raw_columns
    assert len(raw) == 18
    assert len(set(raw)) == 18


def test_dropped_columns_never_reach_generation():
    assert not set(settings.columns.dropped) & set(settings.columns.generation_columns)

"""test model feature """
def test_model_features_exclude_target_and_derived_rule_feature():
    feats = settings.columns.model_features
    assert settings.columns.target not in feats
    assert not any("minus" in f.lower() or "gap" in f.lower() for f in feats)


def test_split_and_seeds():
    assert settings.split.seed == 42
    assert settings.split.holdout_frac == pytest.approx(0.30)
    assert settings.generation.seeds == [0, 1, 2, 3, 4]


def test_threshold_outside_sensitivity_range_is_rejected():
    with pytest.raises(ValueError):
        Threshold(value=0.5, sensitivity=(0.7, 0.9))
