"""Results table, figures and the chapter 8 verdict.

Owner: Gia. Schedule: decision rules Thu 3 Dec (design freeze); results table,
figures and sensitivity rerun Sat 5 Dec.

The decision rules below are written before any generator runs (Technical Plan v2,
"Research questions and decision criteria"; docs/research_design.md). They take one
generator's aggregated evidence and return pass/fail per rule plus the LOBRA outcome.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from config import Thresholds, settings


class Outcome(str, Enum):
    SHARE_OPENLY = "Share openly"
    SHARE_UNDER_AGREEMENT = "Share under agreement"
    DO_NOT_SHARE = "Do not share"
    UNRESOLVED = "Unresolved (no rule in the plan covers this case)"


ATTACKS = ("singling_out", "linkability", "inference")
FIDELITY_RULES = ("fidelity_quality", "fidelity_stockout_rule", "fidelity_other_rules")
UTILITY_RULES = ("utility_ratio", "utility_practical")
ATTACK_RULES = tuple(f"privacy_{a}" for a in ATTACKS)
HARD_PRIVACY_RULES = ("privacy_copies", "privacy_distance")


@dataclass(frozen=True)
class Evidence:
    """Aggregated results for one generator (means over seeds, CIs from stats.py)."""

    # Fidelity
    quality_score: float
    quality_ci_low: float
    lower_bound_quality_ci_high: float  # independent sampling's upper CI bound
    stockout_rule_consistency: float
    capacity_violation_rate: float
    range_violation_rate: float
    unseen_category_rate: float
    # Utility (macro F1 on real_holdout)
    tstr: float
    trtr: float
    small_real: float
    # Privacy
    exact_copies: int
    dcr_p5_synthetic: float
    dcr_p5_holdout: float
    # Upper CI bound of Anonymeter risk per attack (inference: max over protected columns)
    attack_risk_ci_high: dict[str, float] = field(default_factory=dict)


def evaluate_rules(ev: Evidence, th: Thresholds | None = None) -> dict[str, bool]:
    """Pass/fail for every decision rule, keyed by the rule ids in research_design.md."""
    th = th or settings.thresholds
    real_capacity_rate = settings.domain.real_capacity_violation_rate
    missing = set(ATTACKS) - set(ev.attack_risk_ci_high)
    if missing:
        raise ValueError(f"missing Anonymeter results for: {sorted(missing)}")

    rules = {
        "fidelity_quality": ev.quality_score >= th.quality_score.value
        and ev.quality_ci_low > ev.lower_bound_quality_ci_high,
        "fidelity_stockout_rule": ev.stockout_rule_consistency
        >= th.stockout_rule_consistency.value,
        "fidelity_other_rules": ev.capacity_violation_rate <= real_capacity_rate
        and ev.range_violation_rate == 0
        and ev.unseen_category_rate == 0,
        "utility_ratio": ev.trtr > 0 and ev.tstr / ev.trtr >= th.tstr_trtr_ratio.value,
        "utility_practical": ev.tstr >= ev.small_real,
        "privacy_copies": ev.exact_copies <= th.max_exact_copies,
        "privacy_distance": ev.dcr_p5_synthetic >= ev.dcr_p5_holdout,
    }
    for attack in ATTACKS:
        rules[f"privacy_{attack}"] = (
            ev.attack_risk_ci_high[attack] <= th.anonymeter_max_risk.value
        )
    return rules


def verdict(ev: Evidence, th: Thresholds | None = None) -> tuple[Outcome, list[str]]:
    """Apply the decision outcomes. Returns the outcome and the rules that failed."""
    th = th or settings.thresholds
    rules = evaluate_rules(ev, th)
    failed = [name for name, ok in rules.items() if not ok]

    if any(r in failed for r in HARD_PRIVACY_RULES + UTILITY_RULES):
        return Outcome.DO_NOT_SHARE, failed
    if not failed:
        return Outcome.SHARE_OPENLY, failed

    failed_attacks = [r for r in failed if r in ATTACK_RULES]
    if failed == failed_attacks and len(failed_attacks) == 1:
        attack = failed_attacks[0].removeprefix("privacy_")
        _, upper = th.anonymeter_max_risk.sensitivity or (0, th.anonymeter_max_risk.value)
        if ev.attack_risk_ci_high[attack] <= upper:
            return Outcome.SHARE_UNDER_AGREEMENT, failed

    # Fidelity-only failures, several attack failures, or one above the range:
    # gaps listed in docs/research_design.md for the Thursday meeting.
    return Outcome.UNRESOLVED, failed


def main() -> None:
    if settings.design_status != "frozen":
        print("WARNING: decision rules are still 'proposed' (config.design_status).")
    raise NotImplementedError("Results table and figures are scheduled for Sat 5 Dec (owner: Gia).")


if __name__ == "__main__":
    main()
