"""Demo site data rule: example rows come only from the fake fixture, never real data."""

import pandas as pd
import pytest

from config import settings
from src import site


@pytest.fixture
def no_real_data(monkeypatch, tmp_path):
    """Point every real-data location at empty folders: the site must still build."""
    monkeypatch.setattr(settings.paths, "raw_data", tmp_path / "missing.csv")
    monkeypatch.setattr(settings.paths, "processed_dir", tmp_path / "processed")
    monkeypatch.setattr(settings.paths, "synthetic_dir", tmp_path / "synthetic")
    monkeypatch.setattr(settings.paths, "results_dir", tmp_path / "results")


def test_site_builds_without_any_real_data(no_real_data):
    html = site.render(site.build_context())
    for n in range(1, 9):
        assert f'<span class="step-num">{n}</span>' in html
    assert "appear here after" in html  # results pending, not invented


def test_example_rows_come_from_the_fixture(no_real_data):
    fixture = pd.read_csv(settings.paths.fixture)
    ex = site.fixture_examples()
    products = {cell["value"] for r in ex["sample"] for cell in r["cells"][1:2]}
    assert products <= set(fixture["Product_ID"])
    assert ex["record"][2]["value"] in set(fixture["Agent_ID"])


def test_real_histograms_hidden_without_approval(monkeypatch):
    monkeypatch.setattr(site, "FIXTURE_MODE", False)
    monkeypatch.setattr(settings.site, "show_real_histograms", False)
    assert site.histogram_view("gaussian_copula") is None


def test_broken_stockout_flag_is_marked():
    df = pd.DataFrame({"Warehouse_ID": ["W1"], "Product_ID": ["P1"], "hour": [1],
                       "Current_Stock_Level": [100], "Actual_Demand": [50], "Target": [1]})
    row = site._rows(df, 1)[0]
    assert row["broken"] and row["cells"][-1]["broken"]
