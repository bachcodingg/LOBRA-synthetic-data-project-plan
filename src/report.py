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


# --------------------------------------------------------------------------- figures (M3)
# Report figures, real vs best candidate. Colours follow the demo site: real data is the
# gray reference, each generator keeps its own colour whatever its rank.
REAL_COLOR = "#8a8f98"
GENERATOR_COLORS = {"gaussian_copula": "#257de0", "ctgan": "#f47230", "smote": "#00b894",
                    "independent": "#f2a600"}
GENERATOR_LABELS = {"gaussian_copula": "GaussianCopula", "ctgan": "CTGAN", "smote": "SMOTE",
                    "independent": "Independent sampling"}
CANDIDATES = ("gaussian_copula", "ctgan")
# Diverging scale for correlations: two poles, neutral gray at r = 0.
CORRELATION_SCALE = [[0.0, "#b2182b"], [0.5, "#ececec"], [1.0, "#2166ac"]]
FIGURE_LAYOUT = dict(template="plotly_white", font=dict(family="Arial", size=13),
                     margin=dict(l=70, r=30, t=70, b=60), bargap=0.25, bargroupgap=0.04,
                     legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))


def best_candidate(fidelity: pd.DataFrame) -> str:
    """The candidate generator with the highest mean quality score over seeds."""
    means = fidelity[fidelity["generator"].isin(CANDIDATES)].groupby("generator")[
        "quality_score"].mean()
    if means.empty:
        raise ValueError("fidelity.csv has no candidate generator rows")
    return str(means.idxmax())


def numeric_figure(real: pd.DataFrame, synth: pd.DataFrame, generator: str,
                   column: str | None = None, bins: int = 12):
    """Share of rows per bin of one numeric column, same bin edges for both tables."""
    import numpy as np
    import plotly.graph_objects as go

    column = column or settings.columns.stock
    edges = np.histogram_bin_edges(pd.concat([real[column], synth[column]]), bins=bins)
    centers = ((edges[:-1] + edges[1:]) / 2).round(0)
    fig = go.Figure()
    for name, df, color in [("Real (train)", real, REAL_COLOR),
                            (GENERATOR_LABELS[generator], synth, GENERATOR_COLORS[generator])]:
        share = 100 * np.histogram(df[column], edges)[0] / len(df)
        fig.add_bar(x=centers, y=share, name=name, marker_color=color,
                    hovertemplate="%{x:.0f}: %{y:.1f}% of rows<extra>" + name + "</extra>")
    fig.update_layout(title=f"{column}: real vs {GENERATOR_LABELS[generator]}",
                      xaxis_title=column, yaxis_title="Share of rows (%)", **FIGURE_LAYOUT)
    return fig


def categorical_figure(real: pd.DataFrame, synth: pd.DataFrame, generator: str,
                       column: str = "Warehouse_ID"):
    """Share of rows per category of one categorical column."""
    import plotly.graph_objects as go

    categories = sorted(set(real[column].astype(str)) | set(synth[column].astype(str)))
    fig = go.Figure()
    for name, df, color in [("Real (train)", real, REAL_COLOR),
                            (GENERATOR_LABELS[generator], synth, GENERATOR_COLORS[generator])]:
        share = 100 * df[column].astype(str).value_counts(normalize=True)
        fig.add_bar(x=categories, y=[share.get(c, 0.0) for c in categories], name=name,
                    marker_color=color,
                    hovertemplate="%{x}: %{y:.1f}% of rows<extra>" + name + "</extra>")
    fig.update_layout(title=f"{column}: real vs {GENERATOR_LABELS[generator]}",
                      xaxis_title=column, yaxis_title="Share of rows (%)", **FIGURE_LAYOUT)
    return fig


def correlation_figure(real: pd.DataFrame, synth: pd.DataFrame, generator: str):
    """Pearson correlations of the numeric columns and Target, real next to synthetic,
    on one shared scale from -1 to 1."""
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    cols = settings.columns.derived + settings.columns.numeric + [settings.columns.target]
    short = [c.replace("_sec", "").replace("Order_", "").replace("Current_", "")
             .replace("_Level", "").replace("Actual_", "") for c in cols]
    label = GENERATOR_LABELS[generator]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Real (train)", label),
                        horizontal_spacing=0.12)
    for i, df in enumerate([real, synth], start=1):
        corr = df[cols].corr().round(2)
        fig.add_trace(go.Heatmap(z=corr.values, x=short, y=short, zmin=-1, zmax=1, zmid=0,
                                 colorscale=CORRELATION_SCALE, showscale=i == 2,
                                 colorbar=dict(title="r"),
                                 hovertemplate="%{y} vs %{x}: r = %{z}<extra></extra>"),
                      row=1, col=i)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=f"Correlations: real vs {label}", template="plotly_white",
                      font=dict(family="Arial", size=12), margin=dict(l=110, r=30, t=90, b=110))
    return fig


def build_figures(real: pd.DataFrame, synth: pd.DataFrame, generator: str) -> dict:
    return {
        "fidelity_numeric_stock": numeric_figure(real, synth, generator),
        "fidelity_categorical_warehouse": categorical_figure(real, synth, generator),
        "fidelity_correlations": correlation_figure(real, synth, generator),
    }


def figures(out_dir=None, seed: int = 0) -> list:
    """Write the 3 report figures (PNG) for the best candidate's seed-k table."""
    from src.fidelity import read_synthetic
    from src.generate import table_path
    from src.prepare import load_split

    fidelity = pd.read_csv(settings.paths.results_dir / "fidelity.csv")
    generator = best_candidate(fidelity)
    real = load_split("real_train")
    synth = read_synthetic(table_path(generator, seed))
    out_dir = out_dir or settings.paths.results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fig in build_figures(real, synth, generator).items():
        path = out_dir / f"{name}.png"
        size = dict(width=1100, height=520) if name == "fidelity_correlations" else {}
        fig.write_image(path, scale=2, **({"width": 900, "height": 480} | size))
        written.append(path)
        print(f"wrote {path}")
    print(f"best candidate: {GENERATOR_LABELS[generator]} (highest mean quality score), "
          f"seed {seed}")
    return written


def main() -> None:
    import sys

    if "--figures" in sys.argv:
        figures()
        return
    if settings.design_status != "frozen":
        print("WARNING: decision rules are still 'proposed' (config.design_status).")
    raise NotImplementedError(
        "Results table + sensitivity (Ali, A4) and figures (Mahedi, M3): Sat 5 Dec."
    )


if __name__ == "__main__":
    main()
