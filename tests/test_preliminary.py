"""Hand-over summary M4: aggregates only, marks itself preliminary, names what is missing."""

import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location(
    "preliminary_numbers", Path(__file__).parents[1] / "scripts" / "preliminary_numbers.py")
prelim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prelim)


def _fidelity():
    rows = []
    for g in ["independent", "gaussian_copula"]:
        for seed in (0, 1):
            rows.append({"generator": g, "seed": seed, "quality_score": 0.8,
                         "stockout_rule_consistency": 0.9, "capacity_violation_rate": 0.0,
                         "range_violation_rate": 0.0, "unseen_category_rate": 0.0})
    return pd.DataFrame(rows)


def test_summary_is_marked_and_lists_missing_results():
    text = prelim.summary(_fidelity(), None, None)
    assert text.startswith("**PRELIMINARY")
    assert "| GaussianCopula | 0.80 ± 0.00 | 90 ± 0% |" in text
    assert "Still missing: utility, privacy, Anonymeter attacks" in text
    assert "CTGAN |" not in text  # generators without results are left out


def test_fixture_summary_says_it_is_fake():
    assert "FAKE 50-ROW DATA" in prelim.summary(_fidelity(), None, None, fixture=True)
