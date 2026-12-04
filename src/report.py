"""Results table, figures and the chapter 8 verdict.

Owner: decision rules Gia (Thu 3 Dec, done). Results table, verdict and sensitivity
rerun: Ali (task A4); fidelity figures: Mahedi (task M3); Sat 5 Dec. See
docs/work_assignment.md.

The decision rules below are written before any generator runs (Technical Plan v2,
"Research questions and decision criteria"; docs/research_design.md). They take one
generator's aggregated evidence and return pass / fail / pending per rule plus the
LOBRA outcome. A rule is *pending* while the evidence it needs does not exist yet
(e.g. privacy results before Saturday).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import pandas as pd

from config import Thresholds, settings


class Outcome(str, Enum):
    SHARE_OPENLY = "Share openly"
    SHARE_UNDER_AGREEMENT = "Share under agreement"
    DO_NOT_SHARE = "Do not share"
    PENDING = "Pending (evidence still missing)"
    UNRESOLVED = "Unresolved (no rule in the plan covers this case)"


ATTACKS = ("singling_out", "linkability", "inference")
FIDELITY_RULES = ("fidelity_quality", "fidelity_stockout_rule", "fidelity_other_rules")
UTILITY_RULES = ("utility_ratio", "utility_practical")
ATTACK_RULES = tuple(f"privacy_{a}" for a in ATTACKS)
HARD_PRIVACY_RULES = ("privacy_copies", "privacy_distance")
RULE_LABELS = {
    "fidelity_quality": "Quality score high enough and above the weak baseline",
    "fidelity_stockout_rule": "Stockout rule kept in almost every row",
    "fidelity_other_rules": "Other business rules broken no more than in real data",
    "utility_ratio": "Model on synthetic data close to model on real data",
    "utility_practical": "Better than a model on a small real sample",
    "privacy_copies": "No exact copies of real rows",
    "privacy_distance": "Synthetic rows not closer to real rows than unseen real rows",
    "privacy_singling_out": "Singling-out attack risk low",
    "privacy_linkability": "Linkability attack risk low",
    "privacy_inference": "Inference attack risk low",
}

Maybe = bool | None  # None = pending


@dataclass(frozen=True)
class Evidence:
    """Aggregated results for one generator (means over seeds, CIs from stats.py).
    None means the step that produces the value has not run yet."""

    # Fidelity
    quality_score: float | None = None
    quality_ci_low: float | None = None
    lower_bound_quality_ci_high: float | None = None  # independent sampling's upper CI
    stockout_rule_consistency: float | None = None
    capacity_violation_rate: float | None = None
    range_violation_rate: float | None = None
    unseen_category_rate: float | None = None
    # Utility (macro F1 on real_holdout)
    tstr: float | None = None
    trtr: float | None = None
    small_real: float | None = None
    # Privacy
    exact_copies: int | None = None
    dcr_p5_synthetic: float | None = None
    dcr_p5_holdout: float | None = None
    # Upper CI bound of Anonymeter risk per attack (inference: max over protected columns)
    attack_risk_ci_high: dict[str, float] = field(default_factory=dict)


def _known(*values) -> bool:
    return all(v is not None and not (isinstance(v, float) and math.isnan(v)) for v in values)


def evaluate_rules(ev: Evidence, th: Thresholds | None = None) -> dict[str, Maybe]:
    """True / False / None (pending) for every decision rule, keyed by rule id."""
    th = th or settings.thresholds
    real_capacity_rate = settings.domain.real_capacity_violation_rate

    def rule(condition, *needed) -> Maybe:
        return bool(condition()) if _known(*needed) else None

    rules: dict[str, Maybe] = {
        "fidelity_quality": rule(
            lambda: ev.quality_score >= th.quality_score.value
            and ev.quality_ci_low > ev.lower_bound_quality_ci_high,
            ev.quality_score, ev.quality_ci_low, ev.lower_bound_quality_ci_high,
        ),
        "fidelity_stockout_rule": rule(
            lambda: ev.stockout_rule_consistency >= th.stockout_rule_consistency.value,
            ev.stockout_rule_consistency,
        ),
        "fidelity_other_rules": rule(
            lambda: ev.capacity_violation_rate <= real_capacity_rate
            and ev.range_violation_rate == 0
            and ev.unseen_category_rate == 0,
            ev.capacity_violation_rate, ev.range_violation_rate, ev.unseen_category_rate,
        ),
        "utility_ratio": rule(
            lambda: ev.trtr > 0 and ev.tstr / ev.trtr >= th.tstr_trtr_ratio.value,
            ev.tstr, ev.trtr,
        ),
        "utility_practical": rule(lambda: ev.tstr >= ev.small_real, ev.tstr, ev.small_real),
        "privacy_copies": rule(lambda: ev.exact_copies <= th.max_exact_copies, ev.exact_copies),
        "privacy_distance": rule(
            lambda: ev.dcr_p5_synthetic >= ev.dcr_p5_holdout,
            ev.dcr_p5_synthetic, ev.dcr_p5_holdout,
        ),
    }
    for attack in ATTACKS:
        risk = ev.attack_risk_ci_high.get(attack)
        rules[f"privacy_{attack}"] = rule(lambda r=risk: r <= th.anonymeter_max_risk.value, risk)
    return rules


def verdict(ev: Evidence, th: Thresholds | None = None) -> tuple[Outcome, list[str]]:
    """Apply the decision outcomes. Returns the outcome and the rules that failed."""
    th = th or settings.thresholds
    rules = evaluate_rules(ev, th)
    failed = [name for name, ok in rules.items() if ok is False]

    # A hard failure decides the outcome even while other evidence is missing.
    if any(r in failed for r in HARD_PRIVACY_RULES + UTILITY_RULES):
        return Outcome.DO_NOT_SHARE, failed
    if any(ok is None for ok in rules.values()):
        return Outcome.PENDING, failed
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


# --------------------------------------------------------------------------- results -> evidence
def evidence_from_results(
    generator: str,
    fidelity: pd.DataFrame | None = None,
    utility: pd.DataFrame | None = None,
    lower_bound: str = "independent",
    privacy: pd.DataFrame | None = None,
) -> Evidence:
    """Aggregate the per-seed CSVs of one generator into Evidence. Fields whose CSV
    (or column) does not exist yet stay None, so their rules show as pending.

    Privacy: exact copies = the MOST found in any seed (one copied row in any seed
    fails the rule); DCR 5th percentile = mean over seeds; attack risk = mean of the
    upper CI bound over seeds, once Anonymeter columns exist."""
    from src.stats import mean_ci

    values: dict = {}
    if fidelity is not None and generator in set(fidelity["generator"]):
        f = fidelity[fidelity["generator"] == generator]
        q_mean, q_low, _ = mean_ci(f["quality_score"])
        values |= {
            "quality_score": q_mean,
            "quality_ci_low": q_low,
            "stockout_rule_consistency": float(f["stockout_rule_consistency"].mean()),
            "capacity_violation_rate": float(f["capacity_violation_rate"].mean()),
            "range_violation_rate": float(f["range_violation_rate"].mean()),
            "unseen_category_rate": float(f["unseen_category_rate"].mean()),
        }
        lb = fidelity[fidelity["generator"] == lower_bound]
        if len(lb):
            values["lower_bound_quality_ci_high"] = mean_ci(lb["quality_score"])[2]
    if utility is not None:
        u = utility.set_index("train_set")["macro_f1"]
        tstr = utility.loc[(utility["role"] == "TSTR") & (utility["train_set"] == generator)]
        values |= {
            "trtr": float(u.get("TRTR", float("nan"))),
            "small_real": float(u.get("small_real", float("nan"))),
            "tstr": float(tstr["macro_f1"].mean()) if len(tstr) else None,
        }
    if privacy is not None and generator in set(privacy["generator"]):
        p = privacy[privacy["generator"] == generator]
        values |= {
            "exact_copies": int(p["exact_copies"].max()),
            "dcr_p5_synthetic": float(p["dcr_p5_synthetic"].mean()),
            "dcr_p5_holdout": float(p["dcr_p5_holdout"].iloc[0]),
        }
        risks = {a: float(p[f"{a}_risk_ci_high"].mean())
                 for a in ATTACKS if f"{a}_risk_ci_high" in p.columns}
        if risks:
            values["attack_risk_ci_high"] = risks
    return Evidence(**values)


def main() -> None:
    if settings.design_status != "frozen":
        print("WARNING: decision rules are still 'proposed' (config.design_status).")
    raise NotImplementedError(
        "Results table + sensitivity (Ali, A4) and figures (Mahedi, M3): Sat 5 Dec."
    )


if __name__ == "__main__":
    main()
