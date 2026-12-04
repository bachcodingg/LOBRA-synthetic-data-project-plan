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

from config import Threshold, Thresholds, settings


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


def verdict(ev: Evidence, th: Thresholds | None = None,
            close_gaps: bool | None = None) -> tuple[Outcome, list[str]]:
    """Apply the decision outcomes. Returns the outcome and the rules that failed.
    `close_gaps` (default config.decision.close_gaps) applies the proposed answers to
    the plan's three gaps; without it those cases are UNRESOLVED."""
    th = th or settings.thresholds
    close_gaps = settings.decision.close_gaps if close_gaps is None else close_gaps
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
    failed_fidelity = [r for r in failed if r in FIDELITY_RULES]
    _, upper = th.anonymeter_max_risk.sensitivity or (0, th.anonymeter_max_risk.value)
    above_range = [r for r in failed_attacks
                   if ev.attack_risk_ci_high[r.removeprefix("privacy_")] > upper]

    # The plan's rule: utility passes, exactly one attack fails inside its range.
    if failed == failed_attacks and len(failed_attacks) == 1 and not above_range:
        return Outcome.SHARE_UNDER_AGREEMENT, failed

    if close_gaps:
        # Gap 2: two or more failed attacks, or one above the range.
        if len(failed_attacks) >= 2 or above_range:
            return Outcome.DO_NOT_SHARE, failed
        # Gap 1: only fidelity rules fail; utility (the business test) and privacy pass.
        if failed == failed_fidelity:
            return Outcome.SHARE_UNDER_AGREEMENT, failed

    # Not covered (e.g. a fidelity failure plus one attack inside the range).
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


# --------------------------------------------------------------------------- results (A4)
TABLE_ORDER = ["independent", "gaussian_copula", "ctgan", "smote", "real_holdout"]
ROW_LABELS = GENERATOR_LABELS | {"real_holdout": "Real holdout (reference)"}


def _mean_sd(values: pd.Series) -> tuple[float, float]:
    values = values.dropna()
    if values.empty:
        return float("nan"), float("nan")
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def results_table(fidelity: pd.DataFrame, utility: pd.DataFrame | None = None,
                  privacy: pd.DataFrame | None = None) -> pd.DataFrame:
    """The Ch 5 table: one row per generator plus the real holdout, mean and SD over
    seeds. The holdout row's utility is TRTR (a model trained on real data), since
    training on the holdout itself would test on its own rows."""
    trtr = (float(utility.loc[utility["train_set"] == "TRTR", "macro_f1"].iloc[0])
            if utility is not None and (utility["train_set"] == "TRTR").any() else float("nan"))
    rows = []
    for g in TABLE_ORDER:
        f = fidelity[fidelity["generator"] == g]
        if f.empty:
            continue
        row: dict = {"generator": g, "label": ROW_LABELS[g],
                     "n_seeds": int((f["seed"] >= 0).sum()) or 1}
        for m in ["quality_score", "stockout_rule_consistency", "capacity_violation_rate"]:
            row[f"{m}_mean"], row[f"{m}_sd"] = _mean_sd(f[m])
        if utility is not None:
            u = (pd.Series([trtr]) if g == "real_holdout" else
                 utility.loc[(utility["role"] == "TSTR") & (utility["train_set"] == g),
                             "macro_f1"])
            row["macro_f1_mean"], row["macro_f1_sd"] = _mean_sd(u)
            row["ratio_to_trtr"] = row["macro_f1_mean"] / trtr if trtr == trtr else float("nan")
        if privacy is not None and g in set(privacy["generator"]):
            p = privacy[privacy["generator"] == g]
            row["exact_copies_max"] = int(p["exact_copies"].max())
            row["dcr_p5_mean"], row["dcr_p5_sd"] = _mean_sd(p["dcr_p5_synthetic"])
            row["dcr_p5_holdout"] = float(p["dcr_p5_holdout"].iloc[0])
            for a in ATTACKS:
                if f"{a}_risk_ci_high" in p:
                    row[f"{a}_risk_mean"], _ = _mean_sd(p[f"{a}_risk"])
                    row[f"{a}_risk_ci_high_mean"], _ = _mean_sd(p[f"{a}_risk_ci_high"])
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(mean: float, sd: float | None = None, digits: int = 2, pct: bool = False) -> str:
    if mean != mean:
        return "n/a"
    k, d = (100, 0) if pct else (1, digits)
    text = f"{k * mean:.{d}f}"
    if sd is not None and sd == sd and round(k * sd, d) > 0:
        text += f" ± {k * sd:.{d}f}"
    return text + ("%" if pct else "")


def results_markdown(table: pd.DataFrame) -> str:
    """The same table formatted for the report and the slides."""
    def get(r, k):
        return r.get(k, float("nan"))

    head = ("| Generator | Quality score | Stockout rule kept | Stock > capacity | "
            "Macro F1 (TSTR) | % of real-data F1 | Exact copies | DCR p5 (holdout p5) | "
            "Singling out | Linkability | Inference |")
    lines = [head, "|---" * (head.count("|") - 1) + "|"]
    for _, r in table.iterrows():
        dcr = (f"{get(r, 'dcr_p5_mean'):.2f} ({get(r, 'dcr_p5_holdout'):.2f})"
               if get(r, "dcr_p5_mean") == get(r, "dcr_p5_mean") else "n/a")
        copies = get(r, "exact_copies_max")
        lines.append("| " + " | ".join([
            r["label"],
            _fmt(get(r, "quality_score_mean"), get(r, "quality_score_sd")),
            _fmt(get(r, "stockout_rule_consistency_mean"),
                 get(r, "stockout_rule_consistency_sd"), pct=True),
            _fmt(get(r, "capacity_violation_rate_mean"), None, pct=True),
            _fmt(get(r, "macro_f1_mean"), get(r, "macro_f1_sd"), digits=3),
            _fmt(get(r, "ratio_to_trtr"), None, pct=True),
            "n/a" if copies != copies else str(int(copies)),
            dcr,
            *[_fmt(get(r, f"{a}_risk_ci_high_mean"), None, digits=3) for a in ATTACKS],
        ]) + " |")
    lines.append("")
    lines.append("Mean ± SD over seeds. Attack columns: upper 95% CI bound of the Anonymeter "
                 "risk. Real holdout row: utility is TRTR (model trained on real data).")
    return "\n".join(lines)


def verdict_table(fidelity, utility=None, privacy=None, th: Thresholds | None = None,
                  candidates=CANDIDATES) -> pd.DataFrame:
    """Rule x candidate: pass / fail / pending, plus the outcome row."""
    state = {True: "pass", False: "fail", None: "pending"}
    columns = {}
    for g in candidates:
        if g not in set(fidelity["generator"]):
            continue
        ev = evidence_from_results(g, fidelity, utility, privacy=privacy)
        rules = evaluate_rules(ev, th)
        outcome, _ = verdict(ev, th)
        columns[g] = {RULE_LABELS[k]: state[v] for k, v in rules.items()} | {
            "Outcome": outcome.value}
    return pd.DataFrame(columns)


def _with(th: Thresholds, name: str, value: float) -> Thresholds:
    old = getattr(th, name)
    return th.model_copy(update={name: Threshold(value=value, sensitivity=old.sensitivity)})


SENSITIVE = ("quality_score", "stockout_rule_consistency", "tstr_trtr_ratio",
             "anonymeter_max_risk")
# Which end of each range is the strict one ("min" rules: higher is stricter).
STRICT_END = {"quality_score": 1, "stockout_rule_consistency": 1, "tstr_trtr_ratio": 1,
              "anonymeter_max_risk": 0}


def sensitivity(fidelity, utility=None, privacy=None, th: Thresholds | None = None,
                candidates=CANDIDATES) -> pd.DataFrame:
    """Verdict per candidate at the main thresholds, at each end of every sensitivity
    range (one threshold moved at a time), and with all thresholds strict / lenient."""
    th = th or settings.thresholds
    scenarios = [("main thresholds", "", float("nan"), th)]
    for name in SENSITIVE:
        for v in getattr(th, name).sensitivity:
            scenarios.append((f"{name} = {v}", name, v, _with(th, name, v)))
    for label, end in [("all strict", "strict"), ("all lenient", "lenient")]:
        t = th
        for name in SENSITIVE:
            pick = STRICT_END[name] if end == "strict" else 1 - STRICT_END[name]
            t = _with(t, name, getattr(th, name).sensitivity[pick])
        scenarios.append((label, "", float("nan"), t))
    rows = []
    for label, name, value, t in scenarios:
        table = verdict_table(fidelity, utility, privacy, t, candidates)
        rows.append({"scenario": label, "threshold": name, "value": value}
                    | {g: table.loc["Outcome", g] for g in table.columns})
    out = pd.DataFrame(rows)
    main_row = out.iloc[0]
    out["changes_verdict"] = [any(r[g] != main_row[g] for g in candidates if g in out)
                              for _, r in out.iterrows()]
    return out


def main() -> None:
    import sys

    if "--figures" in sys.argv:
        figures()
        return
    results = settings.paths.results_dir

    def read(name):
        path = results / name
        return pd.read_csv(path) if path.exists() else None

    fid, utl, prv = read("fidelity.csv"), read("utility.csv"), read("privacy.csv")
    if fid is None:
        raise FileNotFoundError("fidelity.csv not found; run the pipeline first (make e2e).")
    if settings.design_status != "frozen":
        print("WARNING: decision rules are still 'proposed' (config.design_status).\n")

    table = results_table(fid, utl, prv)
    table.to_csv(results / "results_table.csv", index=False)
    markdown = results_markdown(table)
    (results / "results_table.md").write_text(markdown + "\n", encoding="utf-8")
    verdicts = verdict_table(fid, utl, prv)
    verdicts.to_csv(results / "verdict.csv", index_label="rule")
    sens = sensitivity(fid, utl, prv)
    sens.to_csv(results / "sensitivity.csv", index=False)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(markdown, "\n")
    print(verdicts.rename(columns=GENERATOR_LABELS).to_string(), "\n")
    changed = sens[sens["changes_verdict"]]
    print("Sensitivity: " + ("the verdict is the same in every scenario." if changed.empty
          else "the verdict changes in: " + "; ".join(changed["scenario"])))
    print(f"\nwrote {results}/results_table.csv, results_table.md, verdict.csv, sensitivity.csv")


if __name__ == "__main__":
    main()
