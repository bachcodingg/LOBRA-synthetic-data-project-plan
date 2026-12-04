"""Privacy (RQ3): exact copies, distance to closest record (DCR) and Anonymeter attacks.

Owner: Mahedi (copies, DCR; task M1, done Fri 4 Dec), Ali (Anonymeter; task A3, Sat 5 Dec).
See docs/work_assignment.md.

Scored tables: every <synthetic_dir>/<generator>/seed<k>.csv, plus real_holdout as the
reference row ("real_holdout", seed -1), the same layout as fidelity.csv.

- Exact copies: synthetic rows identical to a real_train row on all 13 generation
  columns (rule: config.thresholds.max_exact_copies).
- DCR: distance from each synthetic row to its nearest real_train row, after scaling
  numeric columns (StandardScaler) and one-hot encoding categoricals, both fitted on
  real_train only (leakage control #2). The 5th percentile is compared with the same
  distance for real_holdout rows, i.e. real rows the generator never saw. A synthetic
  table whose rows sit closer to the training rows than unseen real rows do is
  reproducing training data. DCR is a sanity check only: similarity metrics alone do
  not prove privacy (Ganev & De Cristofaro 2023). Anonymeter is the main evidence.
- Anonymeter (Ali, A3): singling out, linkability (config.privacy.linkability_aux_columns),
  inference per config.privacy.protected_columns, control = real_holdout. Adds
  `<attack>_risk`, `<attack>_risk_ci_low`, `<attack>_risk_ci_high` columns to the same rows.

Output: <results_dir>/privacy.csv, one row per (generator, seed).

    python -m src.privacy
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import settings
from src.fidelity import HOLDOUT_REFERENCE, read_synthetic, synthetic_tables
from src.prepare import load_split

C = settings.columns
DCR_PERCENTILE = settings.thresholds.dcr_percentile  # 5


# --------------------------------------------------------------------------- exact copies
def exact_copies(synth: pd.DataFrame, real_train: pd.DataFrame) -> int:
    """Number of synthetic rows that are identical to some real_train row on every
    generation column. A row copied twice counts twice."""
    cols = C.generation_columns
    real_keys = real_train[cols].drop_duplicates()
    return int(synth[cols].merge(real_keys, on=cols, how="inner").shape[0])


# --------------------------------------------------------------------------- DCR
def dcr_encoder(real_train: pd.DataFrame) -> ColumnTransformer:
    """Scaler + one-hot encoder, fitted on real_train ONLY. Categories that occur only
    in a synthetic or holdout table are encoded as all zeros instead of failing."""
    categorical = C.categorical + [C.target]
    numeric = [c for c in C.generation_columns if c not in categorical]
    encoder = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             categorical),
        ]
    )
    return encoder.fit(real_train[C.generation_columns])


class DistanceToTrain:
    """Nearest-real_train-row distances. Fits the encoder and the neighbour index once
    and reuses them for every synthetic table."""

    def __init__(self, real_train: pd.DataFrame):
        self.encoder = dcr_encoder(real_train)
        # A tree index computes distances exactly; the default brute-force search uses a
        # dot-product shortcut that leaves ~1e-7 noise, so copies would not show as 0.
        self.index = NearestNeighbors(n_neighbors=1, algorithm="ball_tree").fit(
            self._encode(real_train))

    def _encode(self, df: pd.DataFrame) -> np.ndarray:
        return self.encoder.transform(df[C.generation_columns])

    def __call__(self, rows: pd.DataFrame) -> np.ndarray:
        distances, _ = self.index.kneighbors(self._encode(rows))
        return distances[:, 0]


def dcr_summary(distances: np.ndarray) -> dict[str, float]:
    return {
        "dcr_p5": float(np.percentile(distances, DCR_PERCENTILE)),
        "dcr_median": float(np.median(distances)),
        "dcr_zero_rate": float((distances == 0).mean()),
    }


# --------------------------------------------------------------------------- runner
def score_table(
    table: pd.DataFrame,
    real_train: pd.DataFrame,
    distance: DistanceToTrain,
    holdout_p5: float,
) -> dict[str, float]:
    s = dcr_summary(distance(table))
    copies = exact_copies(table, real_train)
    return {
        "exact_copies": copies,
        "exact_copy_rate": copies / len(table),
        "dcr_p5_synthetic": s["dcr_p5"],
        "dcr_median_synthetic": s["dcr_median"],
        "dcr_zero_rate": s["dcr_zero_rate"],
        "dcr_p5_holdout": holdout_p5,
    }


def evaluate(
    real_train: pd.DataFrame,
    real_holdout: pd.DataFrame,
    tables: list[tuple[str, int, Path]],
) -> pd.DataFrame:
    distance = DistanceToTrain(real_train)
    holdout_p5 = dcr_summary(distance(real_holdout))["dcr_p5"]
    rows = [{"generator": HOLDOUT_REFERENCE, "seed": -1}
            | score_table(real_holdout, real_train, distance, holdout_p5)]
    for generator, seed, path in tables:
        rows.append({"generator": generator, "seed": seed}
                    | score_table(read_synthetic(path), real_train, distance, holdout_p5))
    return pd.DataFrame(rows)


def main() -> None:
    tables = synthetic_tables()
    if not tables:
        raise FileNotFoundError("No synthetic tables found; run `make generate` first.")
    results = evaluate(load_split("real_train"), load_split("real_holdout"), tables)
    out = settings.paths.results_dir / "privacy.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)

    cols = ["exact_copies", "dcr_p5_synthetic", "dcr_median_synthetic", "dcr_p5_holdout"]
    summary = results.groupby("generator", sort=False)[cols].mean().round(3)
    summary["distance_rule"] = np.where(
        summary["dcr_p5_synthetic"] >= summary["dcr_p5_holdout"], "pass", "FAIL")
    print(summary.to_string())
    print("\nAnonymeter attacks: not run yet (Ali, task A3, Sat 5 Dec).")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
