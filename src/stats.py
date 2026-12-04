"""Statistics: mean +- SD over seeds, 95% CIs, bootstrap of the holdout, Cliff's delta.

Owner: Ali (task A2 in docs/work_assignment.md). Schedule: Fri 4 Dec.

Three analyses, each written to <results_dir>:
  stats_seeds.csv       per generator and metric: n seeds, mean, SD, 95% t-interval
  stats_bootstrap.csv   per model: macro F1 on real_holdout with a bootstrap 95% CI
                        (config.statistics.bootstrap_resamples resamples of the holdout rows)
  stats_candidates.csv  GaussianCopula vs CTGAN per metric: Cliff's delta, its size, and
                        whether the two t-intervals overlap
No Wilcoxon test: with 5 paired seeds the smallest two-sided p-value is 0.0625, so it can
never reach 0.05 (plan: Statistics).

    python -m src.stats
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy import stats as st

from config import settings

CANDIDATES = ("gaussian_copula", "ctgan")
FIDELITY_METRICS = ["quality_score", "column_shapes", "column_pair_trends",
                    "stockout_rule_consistency", "capacity_violation_rate",
                    "range_violation_rate", "unseen_category_rate"]
PRIVACY_METRICS = ["exact_copies", "dcr_p5_synthetic", "dcr_median_synthetic"]
ATTACK_SUFFIX = "_risk_ci_high"


def mean_ci(values: Iterable[float], level: float | None = None) -> tuple[float, float, float]:
    """Mean and two-sided t confidence interval over seeds (NaNs dropped).
    With one value the interval collapses to the value itself."""
    level = settings.statistics.ci_level if level is None else level
    x = np.asarray([v for v in values if v == v], dtype=float)
    if len(x) == 0:
        return (float("nan"),) * 3
    mean = float(x.mean())
    if len(x) == 1:
        return mean, mean, mean
    half = float(st.t.ppf((1 + level) / 2, df=len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return mean, mean - half, mean + half


# --------------------------------------------------------------------------- bootstrap
def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Binary macro F1 along the last axis, so a (resamples, rows) array gives one score
    per resample. Like sklearn, it averages over the classes that occur in the true or
    the predicted labels."""
    total, present = 0.0, 0
    for c in (0, 1):
        tp = ((y_true == c) & (y_pred == c)).sum(axis=-1)
        fp = ((y_true != c) & (y_pred == c)).sum(axis=-1)
        fn = ((y_true == c) & (y_pred != c)).sum(axis=-1)
        denom = 2 * tp + fp + fn
        total = total + np.divide(2 * tp, denom, out=np.zeros(np.shape(denom), float),
                                  where=denom > 0)
        present = present + (denom > 0)
    return np.divide(total, present, out=np.zeros(np.shape(present), float),
                     where=np.asarray(present) > 0)


def bootstrap_ci(y_true, y_pred, n_resamples: int | None = None, level: float | None = None,
                 seed: int | None = None) -> tuple[float, float, float]:
    """Macro F1 and its percentile bootstrap CI over resamples of the holdout rows."""
    cfg = settings.statistics
    n_resamples = cfg.bootstrap_resamples if n_resamples is None else n_resamples
    level = cfg.ci_level if level is None else level
    rng = np.random.default_rng(cfg.bootstrap_seed if seed is None else seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    idx = rng.integers(0, len(y_true), size=(n_resamples, len(y_true)))
    boot = macro_f1(y_true[idx], y_pred[idx])
    alpha = (1 - level) / 2
    return (float(macro_f1(y_true, y_pred)), float(np.quantile(boot, alpha)),
            float(np.quantile(boot, 1 - alpha)))


def bootstrap_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per model column of holdout_predictions.csv (y_true + one column each)."""
    rows = []
    for col in predictions.columns.drop("y_true"):
        estimate, low, high = bootstrap_ci(predictions["y_true"], predictions[col])
        train_set, _, seed = col.partition("_seed")
        rows.append({"model": col, "train_set": train_set, "seed": int(seed) if seed else -1,
                     "macro_f1": estimate, "boot_low": low, "boot_high": high})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Cliff's delta
def cliffs_delta(a: Iterable[float], b: Iterable[float]) -> float:
    """P(a > b) - P(a < b) over all pairs: +1 when every a beats every b, 0 for ties."""
    a, b = np.asarray(list(a), float), np.asarray(list(b), float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(np.sign(a[:, None] - b[None, :]).mean())


def cliffs_magnitude(delta: float) -> str:
    """Thresholds of Romano et al. (2006)."""
    if delta != delta:
        return "n/a"
    d = abs(delta)
    return ("negligible" if d < 0.147 else "small" if d < 0.33 else
            "medium" if d < 0.474 else "large")


# --------------------------------------------------------------------------- per-seed tables
def per_seed_values(fidelity: pd.DataFrame | None, utility: pd.DataFrame | None,
                    privacy: pd.DataFrame | None) -> pd.DataFrame:
    """Long table: generator, seed, metric, value (synthetic tables only)."""
    parts = []
    if fidelity is not None:
        f = fidelity[fidelity["seed"] >= 0]
        parts.append(f.melt(["generator", "seed"], [m for m in FIDELITY_METRICS if m in f],
                            var_name="metric"))
    if utility is not None:
        u = utility[utility["role"] == "TSTR"].rename(columns={"train_set": "generator"})
        parts.append(u.melt(["generator", "seed"], ["macro_f1"], var_name="metric"))
    if privacy is not None:
        p = privacy[privacy["seed"] >= 0]
        metrics = [m for m in PRIVACY_METRICS if m in p] + [
            c for c in p.columns if c.endswith(ATTACK_SUFFIX)]
        parts.append(p.melt(["generator", "seed"], metrics, var_name="metric"))
    if not parts:
        return pd.DataFrame(columns=["generator", "seed", "metric", "value"])
    return pd.concat(parts, ignore_index=True)


def seed_summary(values: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (generator, metric), g in values.groupby(["generator", "metric"], sort=False):
        mean, low, high = mean_ci(g["value"])
        rows.append({"generator": generator, "metric": metric, "n_seeds": int(g["value"].notna().sum()),
                     "mean": mean, "sd": float(g["value"].std(ddof=1)) if len(g) > 1 else 0.0,
                     "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def compare_candidates(values: pd.DataFrame, a: str = CANDIDATES[0],
                       b: str = CANDIDATES[1]) -> pd.DataFrame:
    rows = []
    for metric, g in values.groupby("metric", sort=False):
        va = g.loc[g["generator"] == a, "value"].dropna()
        vb = g.loc[g["generator"] == b, "value"].dropna()
        if va.empty or vb.empty:
            continue
        delta = cliffs_delta(va, vb)
        _, a_lo, a_hi = mean_ci(va)
        _, b_lo, b_hi = mean_ci(vb)
        rows.append({"metric": metric, f"{a}_mean": va.mean(), f"{b}_mean": vb.mean(),
                     "cliffs_delta": delta, "magnitude": cliffs_magnitude(delta),
                     "ci_overlap": bool(a_lo <= b_hi and b_lo <= a_hi)})
    return pd.DataFrame(rows)


def main() -> None:
    from src.utility import predictions_path

    results = settings.paths.results_dir

    def read(name):
        path = results / name
        return pd.read_csv(path) if path.exists() else None

    values = per_seed_values(read("fidelity.csv"), read("utility.csv"), read("privacy.csv"))
    if values.empty:
        raise FileNotFoundError("No result CSVs found; run `make evaluate` steps first.")
    seeds = seed_summary(values)
    seeds.to_csv(results / "stats_seeds.csv", index=False)
    candidates = compare_candidates(values)
    candidates.to_csv(results / "stats_candidates.csv", index=False)
    print(seeds[seeds["metric"].isin(["quality_score", "macro_f1"])]
          .round(3).to_string(index=False))
    print()
    print(candidates.round(3).to_string(index=False) if len(candidates) else
          "GaussianCopula vs CTGAN: not both available yet")

    if predictions_path().exists():
        boot = bootstrap_table(pd.read_csv(predictions_path()))
        boot.to_csv(results / "stats_bootstrap.csv", index=False)
        print(f"\nbootstrap CIs for {len(boot)} models "
              f"({settings.statistics.bootstrap_resamples} resamples of real_holdout)")
    else:
        print("\nno holdout predictions yet; run `make utility` for the bootstrap CIs")
    print(f"wrote {results}/stats_*.csv")


if __name__ == "__main__":
    main()
