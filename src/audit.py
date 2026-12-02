"""Dataset audit (2 Dec): the evidence behind chapter 3 and the column roles in config.py.

Reproduces the audit findings and the baseline table from the plan:
    profile and cardinality, identifier/personal columns, the stockout rule,
    capacity and range checks, numeric correlations, and the macro-F1 baselines
    (dummy, independent sampling, small real, full real train).

Only aggregates are returned or printed, never real rows.

    python -m src.audit             # real data from config.paths.raw_data
    python -m src.audit --fixture   # 50-row fake fixture (what CI runs)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from config import settings
from src.generate import independent_sample

C = settings.columns


# --------------------------------------------------------------------------- loading
def load_raw(path: Path | None = None, *, allow_fixture: bool = True) -> tuple[pd.DataFrame, str]:
    """Load the raw table. Falls back to the fake fixture if the real file is absent,
    and says so in the returned source label."""
    path = Path(path) if path else settings.paths.raw_data
    if path.exists():
        return pd.read_csv(path), f"real data ({path.name})"
    if not allow_fixture:
        raise FileNotFoundError(
            f"{path} not found. Copy the dataset from the Teams folder to data/raw/ "
            "or set LOBRA_RAW_DATA."
        )
    return pd.read_csv(settings.paths.fixture), "FAKE FIXTURE (real data not found)"


# --------------------------------------------------------------------------- profile
def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, unique count, unique share, missing count, role."""
    roles = {c: "identifier (drop)" for c in C.identifiers}
    roles |= {c: "personal (drop)" for c in C.personal}
    roles |= {c: "no signal (drop)" for c in C.no_signal}
    roles |= {c: "categorical" for c in C.categorical}
    roles |= {c: "numeric" for c in C.numeric}
    roles[C.target] = "target"
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_unique": df.nunique(),
            "unique_share": (df.nunique() / len(df)).round(3),
            "missing": df.isna().sum(),
            "role": [roles.get(c, "UNMAPPED") for c in df.columns],
        }
    )


def unmapped_columns(df: pd.DataFrame) -> list[str]:
    """Columns in the file that config.py does not know about (and vice versa)."""
    return sorted(set(df.columns) ^ set(C.raw_columns))


# --------------------------------------------------------------------------- rules
def stockout_rule_holds(df: pd.DataFrame) -> pd.Series:
    """Per row: does Target == 1 exactly when Actual_Demand > Current_Stock_Level?"""
    return df[C.target].astype(int) == (df[C.demand] > df[C.stock]).astype(int)


def stockout_rule_consistency(df: pd.DataFrame) -> float:
    return float(stockout_rule_holds(df).mean())


def expected_chance_consistency(df: pd.DataFrame) -> float:
    """Consistency expected if Target were independent of demand and stock."""
    p_t = df[C.target].mean()
    p_r = (df[C.demand] > df[C.stock]).mean()
    return float(p_t * p_r + (1 - p_t) * (1 - p_r))


def capacity_violation_rate(df: pd.DataFrame) -> float:
    return float((df[C.stock] > df[C.capacity]).mean())


def range_violation_rates(df: pd.DataFrame) -> dict[str, float]:
    d = settings.domain
    t_lo, t_hi = d.temperature_range
    h_lo, h_hi = d.humidity_range
    return {
        C.temperature: float((~df[C.temperature].between(t_lo, t_hi)).mean()),
        C.humidity: float((~df[C.humidity].between(h_lo, h_hi)).mean()),
    }


# --------------------------------------------------------------------------- structure
def numeric_correlations(df: pd.DataFrame) -> pd.DataFrame:
    return df[C.numeric + [C.target]].corr()


def strongest_pairs(df: pd.DataFrame, k: int = 5) -> pd.Series:
    corr = numeric_correlations(df)
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    return corr.where(mask).stack().abs().sort_values(ascending=False).head(k)


# --------------------------------------------------------------------------- baselines
def quick_baseline(df: pd.DataFrame, seed: int | None = None) -> pd.Series:
    """Macro F1 on a stratified 70/30 holdout, gradient boosting on the 8 raw numeric
    columns (the audit's go/no-go, not the final XGBoost utility protocol)."""
    seed = settings.split.seed if seed is None else seed
    X_cols, y_col = C.numeric, C.target
    train, hold = train_test_split(
        df[X_cols + [y_col]],
        test_size=settings.split.holdout_frac,
        stratify=df[y_col],
        random_state=seed,
    )
    small = train.sample(frac=settings.split.small_frac, random_state=seed)

    def score(model, fit_df: pd.DataFrame) -> float:
        if fit_df[y_col].nunique() < 2:
            return float("nan")  # tiny samples (fixture) can miss a class
        model.fit(fit_df[X_cols], fit_df[y_col])
        return float(f1_score(hold[y_col], model.predict(hold[X_cols]), average="macro"))

    gb = lambda: GradientBoostingClassifier(random_state=seed)  # noqa: E731
    return pd.Series(
        {
            "Dummy (majority)": score(DummyClassifier(strategy="most_frequent"), train),
            "Independent column sampling (lower bound)": score(
                gb(), independent_sample(train, seed=seed)
            ),
            f"Small real sample, {len(small)} rows": score(gb(), small),
            f"Full real train, {len(train)} rows (TRTR)": score(gb(), train),
        },
        name="macro_f1_holdout",
    )


# --------------------------------------------------------------------------- summary
def summary(df: pd.DataFrame) -> dict[str, object]:
    ind = independent_sample(df, seed=settings.split.seed)
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_values": int(df.isna().sum().sum()),
        "unmapped_columns": unmapped_columns(df),
        "positive_rate": round(float(df[C.target].mean()), 3),
        "stockout_rule_consistency": round(stockout_rule_consistency(df), 4),
        "independent_sample_rule_consistency": round(stockout_rule_consistency(ind), 4),
        "chance_rule_consistency": round(expected_chance_consistency(df), 4),
        "capacity_violation_rate": round(capacity_violation_rate(df), 4),
        "range_violation_rates": {k: round(v, 4) for k, v in range_violation_rates(df).items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixture", action="store_true", help="use the fake fixture")
    parser.add_argument("--data", type=Path, default=None, help="path to the raw CSV")
    args = parser.parse_args()

    if args.fixture:
        df, source = pd.read_csv(settings.paths.fixture), "FAKE FIXTURE"
    else:
        df, source = load_raw(args.data, allow_fixture=False)

    print(f"== Dataset audit on {source} ==")
    for key, value in summary(df).items():
        print(f"{key:40s} {value}")
    print("\nStrongest |r| pairs:")
    print(strongest_pairs(df).round(3).to_string())
    print("\nBaselines (macro F1 on holdout):")
    print(quick_baseline(df).round(3).to_string())


if __name__ == "__main__":
    main()
