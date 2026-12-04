"""Privacy (RQ3): exact copies, distance to closest record (DCR) and Anonymeter attacks.

Owner: Mahedi (copies, DCR; task M1), Ali (Anonymeter; task A3). Done Fri 4 Dec.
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
- Anonymeter: singling out (multivariate queries), linkability (the attacker's own-order
  columns config.privacy.linkability_aux_columns joined with the other non-protected
  columns), inference once per config.privacy.protected_columns; control = real_holdout,
  n_attacks capped at its size. Adds `<attack>_risk`, `_risk_ci_low`, `_risk_ci_high`
  columns. Anonymeter needs numpy<1.27, so it runs in its own environment
  (`make venv-privacy`); without it the attack columns are absent and the rules pending.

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


# --------------------------------------------------------------------------- Anonymeter (A3)
ATTACKS = ("singling_out", "linkability", "inference")


def anonymeter_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("anonymeter") is not None


def linkability_columns() -> tuple[list[str], list[str]]:
    """The two column sets an attacker joins: what they know from their own orders
    (config.privacy.linkability_aux_columns) and the remaining non-protected columns
    they can observe elsewhere. Protected columns are in neither set."""
    known = list(settings.privacy.linkability_aux_columns)
    hidden = set(known) | set(settings.privacy.protected_columns)
    other = [c for c in C.generation_columns if c not in hidden]
    return known, other


def _risk(evaluator, prefix: str) -> dict[str, float]:
    r = evaluator.risk(confidence_level=settings.statistics.ci_level)
    return {f"{prefix}_risk": float(r.value), f"{prefix}_risk_ci_low": float(r.ci[0]),
            f"{prefix}_risk_ci_high": float(r.ci[1])}


def _nan(prefix: str) -> dict[str, float]:
    nan = float("nan")
    return {f"{prefix}_risk": nan, f"{prefix}_risk_ci_low": nan, f"{prefix}_risk_ci_high": nan}


def anonymeter_attacks(synth: pd.DataFrame, real_train: pd.DataFrame,
                       real_holdout: pd.DataFrame, seed: int = 0) -> dict[str, float]:
    """Anonymeter's three attacks with real_holdout as the control set. Risk and its CI
    per attack; inference runs once per protected column and reports each column plus
    the column with the highest upper CI bound as `inference_*` (decision gap 3).

    Seeding: singling out takes a seed; the other attacks pick their targets with
    pandas' sample(), which follows numpy's global seed, so that is set before each
    attack. (Anonymeter's random-guess baseline for linkability stays unseeded; it does
    not enter the reported risk.)"""
    import warnings

    from anonymeter.evaluators import (InferenceEvaluator, LinkabilityEvaluator,
                                       SinglingOutEvaluator)

    cfg = settings.privacy
    cols = C.generation_columns
    ori, syn, control = real_train[cols], synth[cols], real_holdout[cols]
    n = int(min(cfg.n_attacks, len(control), len(ori)))
    out: dict[str, float] = {"n_attacks": n}

    attacks = {
        "singling_out": lambda: SinglingOutEvaluator(
            ori=ori, syn=syn, control=control, n_attacks=n, n_cols=cfg.singling_out_n_cols,
            max_attempts=cfg.singling_out_max_attempts, seed=seed,
        ).evaluate(mode=cfg.singling_out_mode),
        "linkability": lambda: LinkabilityEvaluator(
            ori=ori, syn=syn, control=control, n_attacks=n, aux_cols=linkability_columns(),
            n_neighbors=cfg.linkability_n_neighbors,
        ).evaluate(n_jobs=1),
    }
    for col in cfg.protected_columns:
        aux = [c for c in cols if c != col]
        regression = col not in C.categorical and col != C.target
        attacks[f"inference_{col}"] = lambda col=col, aux=aux, regression=regression: (
            InferenceEvaluator(ori=ori, syn=syn, control=control, aux_cols=aux, secret=col,
                               regression=regression, n_attacks=n).evaluate(n_jobs=1))

    for name, run in attacks.items():
        try:
            np.random.seed(seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out |= _risk(run(), name)
        except Exception as exc:  # report and keep going: one failed attack is a finding
            print(f"  {name}: failed ({type(exc).__name__}: {exc})")
            out |= _nan(name)

    per_column = {c: out[f"inference_{c}_risk_ci_high"] for c in cfg.protected_columns}
    known = {c: v for c, v in per_column.items() if v == v}
    if known:
        worst = max(known, key=known.get)
        out |= {k.replace(f"inference_{worst}", "inference"): v
                for k, v in out.items() if k.startswith(f"inference_{worst}_")}
        out["inference_worst_column"] = worst
    else:
        out |= _nan("inference")
    return out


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
    attacks: bool | None = None,
) -> pd.DataFrame:
    """Copies and DCR always; Anonymeter attacks when it is installed (or attacks=True).
    The real_holdout reference row gets no attack scores: it is the control set."""
    attacks = anonymeter_available() if attacks is None else attacks
    distance = DistanceToTrain(real_train)
    holdout_p5 = dcr_summary(distance(real_holdout))["dcr_p5"]
    rows = [{"generator": HOLDOUT_REFERENCE, "seed": -1}
            | score_table(real_holdout, real_train, distance, holdout_p5)]
    for generator, seed, path in tables:
        synth = read_synthetic(path)
        row = {"generator": generator, "seed": seed} | score_table(
            synth, real_train, distance, holdout_p5)
        if attacks:
            print(f"Anonymeter: {generator} seed {seed}")
            row |= anonymeter_attacks(synth, real_train, real_holdout,
                                      seed=settings.split.seed + seed)
        rows.append(row)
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
    risk_cols = [f"{a}_risk_ci_high" for a in ATTACKS if f"{a}_risk_ci_high" in results]
    if risk_cols:
        print("\nAnonymeter risk, upper 95% CI bound (threshold "
              f"{settings.thresholds.anonymeter_max_risk.value}):")
        print(results[results["seed"] >= 0].groupby("generator", sort=False)[risk_cols]
              .mean().round(3).to_string())
    else:
        print("\nAnonymeter not installed in this environment: attack rules stay pending. "
              "Run `make venv-privacy` once, then `make privacy`.")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
