"""Fidelity (RQ1): SDMetrics quality + business rules for every synthetic table.

Owner: Mahedi (first version written for the Thu 3 Dec end-to-end run; Mahedi owns
review and extensions). Schedule: Thu 3 Dec pm.

Scored tables: every <synthetic_dir>/<generator>/seed<k>.csv, plus real_holdout as the
upper reference ("real_holdout", seed -1). All are compared with real_train.

- SDMetrics QualityReport (overall, column shapes, column pair trends) and
  DiagnosticReport (data validity, data structure).
- Business rules, share of rows breaking each:
    (1) stockout rule: Target = 1 exactly when Actual_Demand > Current_Stock_Level
    (2) stock > capacity (reference rate config.domain.real_capacity_violation_rate)
    (3) temperature or humidity outside the real ranges
    (4) Section_ID / Warehouse_ID / Product_ID value not seen in real_train
Output: <results_dir>/fidelity.csv, one row per (generator, seed).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from config import settings
from src import audit
from src.generate import TABLE, sdv_metadata
from src.prepare import load_split

C = settings.columns
HOLDOUT_REFERENCE = "real_holdout"


# --------------------------------------------------------------------------- rules
def unseen_category_rows(synth: pd.DataFrame, real: pd.DataFrame) -> pd.Series:
    """Per row: does any categorical value not occur in the real training data?"""
    unseen = pd.Series(False, index=synth.index)
    for col in C.categorical:
        unseen |= ~synth[col].astype(str).isin(set(real[col].astype(str)))
    return unseen


def range_violation_rows(df: pd.DataFrame) -> pd.Series:
    d = settings.domain
    t_lo, t_hi = d.temperature_range
    h_lo, h_hi = d.humidity_range
    return ~df[C.temperature].between(t_lo, t_hi) | ~df[C.humidity].between(h_lo, h_hi)


def business_rules(synth: pd.DataFrame, real: pd.DataFrame) -> dict[str, float]:
    return {
        "stockout_rule_consistency": audit.stockout_rule_consistency(synth),
        "capacity_violation_rate": audit.capacity_violation_rate(synth),
        "range_violation_rate": float(range_violation_rows(synth).mean()),
        "unseen_category_rate": float(unseen_category_rows(synth, real).mean()),
    }


# --------------------------------------------------------------------------- SDMetrics
def sdmetrics_scores(synth: pd.DataFrame, real: pd.DataFrame) -> dict[str, float]:
    from sdmetrics.reports.single_table.diagnostic_report import DiagnosticReport
    from sdmetrics.reports.single_table.quality_report import QualityReport

    metadata = sdv_metadata(real).to_dict()["tables"][TABLE]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quality = QualityReport()
        quality.generate(real, synth, metadata, verbose=False)
        diagnostic = DiagnosticReport()
        diagnostic.generate(real, synth, metadata, verbose=False)
    q = quality.get_properties().set_index("Property")["Score"]
    d = diagnostic.get_properties().set_index("Property")["Score"]
    return {
        "quality_score": float(quality.get_score()),
        "column_shapes": float(q["Column Shapes"]),
        "column_pair_trends": float(q["Column Pair Trends"]),
        "diagnostic_validity": float(d["Data Validity"]),
        "diagnostic_structure": float(d["Data Structure"]),
    }


def score_table(synth: pd.DataFrame, real: pd.DataFrame) -> dict[str, float]:
    return sdmetrics_scores(synth, real) | business_rules(synth, real)


# --------------------------------------------------------------------------- runner
def synthetic_tables(synthetic_dir: Path | None = None) -> list[tuple[str, int, Path]]:
    root = synthetic_dir or settings.paths.synthetic_dir
    found = []
    for path in sorted(root.glob("*/seed*.csv")):
        found.append((path.parent.name, int(path.stem.removeprefix("seed")), path))
    return found


def read_synthetic(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={c: str for c in C.categorical})


def evaluate(
    real_train: pd.DataFrame,
    real_holdout: pd.DataFrame,
    tables: list[tuple[str, int, Path]],
) -> pd.DataFrame:
    rows = [{"generator": HOLDOUT_REFERENCE, "seed": -1} | score_table(real_holdout, real_train)]
    for generator, seed, path in tables:
        rows.append({"generator": generator, "seed": seed}
                    | score_table(read_synthetic(path), real_train))
    return pd.DataFrame(rows)


def main() -> None:
    tables = synthetic_tables()
    if not tables:
        raise FileNotFoundError("No synthetic tables found; run `make generate` first.")
    results = evaluate(load_split("real_train"), load_split("real_holdout"), tables)
    out = settings.paths.results_dir / "fidelity.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)

    cols = ["quality_score", "column_shapes", "column_pair_trends",
            "stockout_rule_consistency", "capacity_violation_rate"]
    print(results.groupby("generator", sort=False)[cols].mean().round(3).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
