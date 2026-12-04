"""Decision rules (docs/research_design.md) behave as written, before any results exist."""

from dataclasses import replace

import pytest

from config import settings
from src.report import Evidence, Outcome, evaluate_rules, verdict

PASS = Evidence(
    quality_score=0.86, quality_ci_low=0.84, lower_bound_quality_ci_high=0.62,
    stockout_rule_consistency=0.97, capacity_violation_rate=0.03,
    range_violation_rate=0.0, unseen_category_rate=0.0,
    tstr=0.93, trtr=0.989, small_real=0.90,
    exact_copies=0, dcr_p5_synthetic=1.2, dcr_p5_holdout=1.1,
    attack_risk_ci_high={"singling_out": 0.04, "linkability": 0.03, "inference": 0.06},
)


def with_attack(**risks) -> Evidence:
    return replace(PASS, attack_risk_ci_high={**PASS.attack_risk_ci_high, **risks})


def test_all_rules_pass_means_share_openly():
    assert all(evaluate_rules(PASS).values())
    assert verdict(PASS) == (Outcome.SHARE_OPENLY, [])


@pytest.mark.parametrize("change, rule", [
    ({"exact_copies": 1}, "privacy_copies"),
    ({"dcr_p5_synthetic": 0.9}, "privacy_distance"),
    ({"tstr": 0.85, "small_real": 0.80}, "utility_ratio"),  # 0.85 / 0.989 = 0.86
    ({"small_real": 0.95}, "utility_practical"),
])
def test_hard_failures_mean_do_not_share(change, rule):
    outcome, failed = verdict(replace(PASS, **change))
    assert outcome is Outcome.DO_NOT_SHARE
    assert rule in failed


def test_one_attack_inside_range_means_share_under_agreement():
    outcome, failed = verdict(with_attack(linkability=0.15))
    assert outcome is Outcome.SHARE_UNDER_AGREEMENT
    assert failed == ["privacy_linkability"]


def test_one_attack_above_range_does_not_share_with_gaps_closed():
    assert verdict(with_attack(inference=0.25))[0] is Outcome.DO_NOT_SHARE
    assert verdict(with_attack(inference=0.25), close_gaps=False)[0] is Outcome.UNRESOLVED


def test_two_attacks_failing_does_not_share_with_gaps_closed():
    ev = with_attack(linkability=0.12, inference=0.12)
    assert verdict(ev)[0] is Outcome.DO_NOT_SHARE
    assert verdict(ev, close_gaps=False)[0] is Outcome.UNRESOLVED


def test_fidelity_only_failure_shares_under_agreement_with_gaps_closed():
    outcome, failed = verdict(replace(PASS, stockout_rule_consistency=0.80))
    assert outcome is Outcome.SHARE_UNDER_AGREEMENT
    assert failed == ["fidelity_stockout_rule"]
    ev = replace(PASS, stockout_rule_consistency=0.80)
    assert verdict(ev, close_gaps=False)[0] is Outcome.UNRESOLVED


def test_fidelity_failure_plus_one_attack_stays_unresolved():
    ev = replace(with_attack(linkability=0.15), stockout_rule_consistency=0.80)
    assert verdict(ev)[0] is Outcome.UNRESOLVED


def test_quality_must_beat_lower_bound_ci():
    assert not evaluate_rules(replace(PASS, quality_ci_low=0.60))["fidelity_quality"]


def test_capacity_violations_above_real_rate_fail():
    rate = settings.domain.real_capacity_violation_rate + 0.01
    assert not evaluate_rules(replace(PASS, capacity_violation_rate=rate))["fidelity_other_rules"]


def test_looser_threshold_inside_sensitivity_range_changes_verdict():
    th = settings.thresholds.model_copy(update={
        "tstr_trtr_ratio": settings.thresholds.tstr_trtr_ratio.model_copy(update={"value": 0.80})
    })
    assert verdict(replace(PASS, tstr=0.85, small_real=0.80), th)[0] is Outcome.SHARE_OPENLY


def test_missing_evidence_is_pending_not_an_error():
    ev = replace(PASS, attack_risk_ci_high={"singling_out": 0.01})
    rules = evaluate_rules(ev)
    assert rules["privacy_linkability"] is None and rules["privacy_singling_out"] is True
    assert verdict(ev)[0] is Outcome.PENDING


def test_hard_failure_decides_even_while_privacy_is_pending():
    ev = Evidence(tstr=0.5, trtr=0.99, small_real=0.9)
    assert verdict(ev)[0] is Outcome.DO_NOT_SHARE


def test_nan_counts_as_pending():
    assert evaluate_rules(replace(PASS, small_real=float("nan")))["utility_practical"] is None


def test_evidence_from_results_aggregates_seeds():
    import pandas as pd
    from src.report import evidence_from_results

    fid = pd.DataFrame({
        "generator": ["independent"] * 3 + ["gaussian_copula"] * 3,
        "quality_score": [0.60, 0.61, 0.62, 0.84, 0.85, 0.86],
        "stockout_rule_consistency": [0.56, 0.57, 0.58, 0.96, 0.97, 0.98],
        "capacity_violation_rate": [0.03] * 6, "range_violation_rate": [0.0] * 6,
        "unseen_category_rate": [0.0] * 6,
    })
    utl = pd.DataFrame({
        "role": ["floor", "ceiling", "practical", "TSTR", "TSTR"],
        "train_set": ["dummy", "TRTR", "small_real", "gaussian_copula", "gaussian_copula"],
        "macro_f1": [0.41, 0.99, 0.90, 0.94, 0.96],
    })
    ev = evidence_from_results("gaussian_copula", fid, utl)
    assert ev.quality_score == pytest.approx(0.85)
    assert ev.tstr == pytest.approx(0.95)
    assert ev.lower_bound_quality_ci_high < ev.quality_ci_low
    rules = evaluate_rules(ev)
    assert rules["fidelity_quality"] and rules["utility_ratio"] and rules["utility_practical"]
    assert verdict(ev)[0] is Outcome.PENDING  # privacy not run yet


def test_design_status_is_explicit():
    assert settings.design_status in {"proposed", "frozen"}
