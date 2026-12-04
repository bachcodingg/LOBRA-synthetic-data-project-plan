"""Report A4: results table, verdict table and sensitivity rerun."""

import pandas as pd
import pytest

from config import settings
from src.report import results_markdown, results_table, sensitivity, verdict_table


def _results(gc_quality=0.85, gc_rule=0.97, gc_f1=0.95, attack=0.08):
    fid, utl, prv = [], [], []
    spec = {"independent": (0.70, 0.56, 0.50), "gaussian_copula": (gc_quality, gc_rule, gc_f1),
            "ctgan": (0.75, 0.80, 0.70)}
    fid.append({"generator": "real_holdout", "seed": -1, "quality_score": 0.9,
                "stockout_rule_consistency": 1.0, "capacity_violation_rate": 0.03,
                "range_violation_rate": 0.0, "unseen_category_rate": 0.0})
    prv.append({"generator": "real_holdout", "seed": -1, "exact_copies": 0,
                "dcr_p5_synthetic": 1.0, "dcr_p5_holdout": 1.0})
    for g, (q, rule, f1) in spec.items():
        for seed, jitter in enumerate([-0.01, 0.0, 0.01]):
            fid.append({"generator": g, "seed": seed, "quality_score": q + jitter,
                        "stockout_rule_consistency": rule, "capacity_violation_rate": 0.02,
                        "range_violation_rate": 0.0, "unseen_category_rate": 0.0})
            utl.append({"role": "TSTR", "train_set": g, "seed": seed, "macro_f1": f1 + jitter})
            prv.append({"generator": g, "seed": seed, "exact_copies": 0,
                        "dcr_p5_synthetic": 1.2, "dcr_p5_holdout": 1.0}
                       | {f"{a}_risk": attack - 0.02 for a in
                          ("singling_out", "linkability", "inference")}
                       | {f"{a}_risk_ci_high": attack for a in
                          ("singling_out", "linkability", "inference")})
    utl += [{"role": "floor", "train_set": "dummy", "seed": -1, "macro_f1": 0.41},
            {"role": "ceiling", "train_set": "TRTR", "seed": -1, "macro_f1": 0.99},
            {"role": "practical", "train_set": "small_real", "seed": -1, "macro_f1": 0.90}]
    return pd.DataFrame(fid), pd.DataFrame(utl), pd.DataFrame(prv)


def test_results_table_rows_and_values():
    fid, utl, prv = _results()
    table = results_table(fid, utl, prv).set_index("generator")
    assert list(table.index) == ["independent", "gaussian_copula", "ctgan", "real_holdout"]
    assert table.loc["gaussian_copula", "quality_score_mean"] == pytest.approx(0.85)
    assert table.loc["gaussian_copula", "n_seeds"] == 3
    assert table.loc["real_holdout", "macro_f1_mean"] == pytest.approx(0.99)  # TRTR
    assert table.loc["gaussian_copula", "ratio_to_trtr"] == pytest.approx(0.95 / 0.99)
    assert table.loc["gaussian_copula", "inference_risk_ci_high_mean"] == pytest.approx(0.08)
    text = results_markdown(table.reset_index())
    assert "| GaussianCopula | 0.85 ± 0.01 | 97% |" in text
    assert text.splitlines()[1].count("---") == 11


def test_verdict_table_share_openly_when_everything_passes():
    fid, utl, prv = _results()
    table = verdict_table(fid, utl, prv)
    assert table.loc["Outcome", "gaussian_copula"] == "Share openly"
    assert (table["gaussian_copula"].drop("Outcome") == "pass").all()
    assert table.loc["Outcome", "ctgan"] == "Do not share"  # utility fails


def test_verdict_is_pending_without_privacy_results():
    fid, utl, _ = _results()
    assert verdict_table(fid, utl).loc["Outcome", "gaussian_copula"].startswith("Pending")


def test_sensitivity_flags_thresholds_that_change_the_verdict():
    # Quality 0.85 passes at 0.80 but fails at the strict end, 0.90.
    fid, utl, prv = _results(gc_quality=0.85)
    sens = sensitivity(fid, utl, prv).set_index("scenario")
    assert sens.loc["main thresholds", "gaussian_copula"] == "Share openly"
    assert sens.loc["quality_score = 0.9", "gaussian_copula"] != "Share openly"
    assert sens.loc["quality_score = 0.9", "changes_verdict"]
    assert not sens.loc["quality_score = 0.7", "changes_verdict"]
    assert sens.loc["all strict", "changes_verdict"]
    expected = 1 + 2 * 4 + 2  # main + both ends of 4 ranges + all strict / lenient
    assert len(sens) == expected


def test_one_attack_inside_range_gives_share_under_agreement():
    fid, utl, prv = _results(attack=0.08)
    prv.loc[prv["generator"] == "gaussian_copula", "linkability_risk_ci_high"] = 0.15
    assert verdict_table(fid, utl, prv).loc["Outcome", "gaussian_copula"] == \
        "Share under agreement"
    th = settings.thresholds
    assert th.anonymeter_max_risk.sensitivity[1] >= 0.15
