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


# --------------------------------------------------------------------------- A5
def test_privacy_view_aggregates_attacks_and_closeness():
    import pandas as pd

    from src.site import privacy_view

    prv = pd.DataFrame({
        "generator": ["real_holdout", "gaussian_copula", "gaussian_copula", "smote"],
        "seed": [-1, 0, 1, 0],
        "exact_copies": [0, 0, 0, 3],
        "dcr_p5_synthetic": [2.0, 2.2, 2.4, 0.5],
        "dcr_p5_holdout": [2.0] * 4,
        "singling_out_risk": [None, 0.02, 0.04, 0.3],
        "singling_out_risk_ci_low": [None, 0.0, 0.0, 0.2],
        "singling_out_risk_ci_high": [None, 0.06, 0.08, 0.4],
    })
    view = privacy_view(prv)
    assert [a["key"] for a in view["attacks"]] == ["singling_out"]
    bars = {b["key"]: b for b in view["attacks"][0]["bars"]}
    assert bars["gaussian_copula"]["risk"] == 0.03 and bars["gaussian_copula"]["high"] == 0.07
    basic = {b["label"]: b for b in view["basic"]}
    assert basic["GaussianCopula"]["copies_ok"] and basic["GaussianCopula"]["dcr_ok"]
    assert not basic["SMOTE"]["copies_ok"] and not basic["SMOTE"]["dcr_ok"]
    assert privacy_view(None) is None


def test_smote_examples_are_flagged_as_near_copies():
    import importlib.util

    import pytest

    if importlib.util.find_spec("imblearn") is None:
        pytest.skip("imbalanced-learn not installed")
    from src.site import fixture_examples

    tables = {t["key"]: t for t in fixture_examples()["tables"]}
    assert tables["smote"]["near_count"] >= tables["independent"]["near_count"]
    assert tables["smote"]["near_count"] > 0


def test_privacy_headline_names_attacks_above_the_pass_mark():
    from src.site import privacy_headline

    bars = lambda high: [{"key": "gaussian_copula", "label": "GaussianCopula", "high": high},
                         {"key": "smote", "label": "SMOTE", "high": 0.9}]
    attacks = [{"key": "singling_out", "bars": bars(0.21)},
               {"key": "linkability", "bars": bars(0.01)},
               {"key": "inference", "bars": bars(0.14)}]
    text = privacy_headline(attacks, 0.1)
    assert text.startswith("Two attacks go above the 0.1")
    assert "single out a real record or guess a hidden value" in text
    assert "up to 0.21" in text  # SMOTE is not a candidate, so its 0.9 is ignored
    safe = [{"key": a["key"], "bars": bars(0.05)} for a in attacks]
    assert privacy_headline(safe, 0.1).startswith("Both candidates keep every attack below")
