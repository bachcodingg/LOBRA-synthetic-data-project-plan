"""Generators x seeds -> synthetic tables in <synthetic_dir>/<generator>/seed<k>.csv.

Owner: Gia. Schedule: independent sampling + GaussianCopula Thu 3 Dec pm, CTGAN +
SMOTE and the 5-seed loop Fri 4 Dec (all done).

Generators (config.generation.generators):
    independent      lower bound: each column drawn separately from real_train
    gaussian_copula  candidate 1 (SDV)
    ctgan            candidate 2 (SDV), config.generation.ctgan_epochs (300; 10 on the fixture)
    smote            leaky reference (SMOTENC from imbalanced-learn)
Every synthetic table has the same row count, columns and dtypes as real_train,
and only real_train is ever passed in.

    python -m src.generate                         # all generators, all seeds
    python -m src.generate --generators independent --seeds 0
"""

from __future__ import annotations

import argparse
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings

C = settings.columns
TABLE = "warehouse"
Generator = Callable[[pd.DataFrame, int], pd.DataFrame]
# Optional library each generator needs (the core Docker image has neither).
REQUIRES = {"gaussian_copula": "sdv", "ctgan": "sdv", "smote": "imblearn"}


def _match_schema(synth: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """Same columns, order and dtypes as the real table (leakage control #5)."""
    return synth[list(real.columns)].astype(real.dtypes.to_dict()).reset_index(drop=True)


def independent_sample(real: pd.DataFrame, seed: int, n: int | None = None) -> pd.DataFrame:
    """Lower-bound generator: sample every column independently from its empirical
    distribution. Keeps column shapes, destroys every link between columns
    (including the stockout rule)."""
    rng = np.random.default_rng(seed)
    n = len(real) if n is None else n
    out = {
        col: real[col].to_numpy()[rng.integers(0, len(real), n)] for col in real.columns
    }
    return _match_schema(pd.DataFrame(out), real)


def sdv_metadata(real: pd.DataFrame):
    """SDV metadata from config column roles, in the data's column order. Explicit
    roles stop SDV from guessing that Product_ID-like strings are identifiers."""
    from sdv.metadata import Metadata

    categorical = set(C.categorical) | {C.target}
    md = Metadata()
    md.add_table(TABLE)
    for col in real.columns:
        md.add_column(
            col, sdtype="categorical" if col in categorical else "numerical", table_name=TABLE
        )
    md.validate()
    return md


def gaussian_copula(real: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Candidate 1. SDV fixes its own random state, so without an explicit seed every
    run returns the same table; the seed must be set after fit()."""
    from sdv.single_table import GaussianCopulaSynthesizer

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*save_to_json.*")
        synth = GaussianCopulaSynthesizer(sdv_metadata(real))
        synth.fit({TABLE: real})
    synth._set_random_state(seed)
    out = synth.sample(len(real))
    return _match_schema(out[TABLE] if isinstance(out, dict) else out, real)


def ctgan(real: pd.DataFrame, seed: int, epochs: int | None = None) -> pd.DataFrame:
    """Candidate 2. CTGAN's training is random (network init, batches), so the global
    numpy/torch seeds are set before fit() and SDV's sampling seed after it; the same
    seed then gives the same table on the same machine and library versions."""
    import torch
    from sdv.single_table import CTGANSynthesizer

    torch.manual_seed(seed)
    np.random.seed(seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*save_to_json.*")
        synth = CTGANSynthesizer(
            sdv_metadata(real), epochs=epochs or settings.generation.effective_ctgan_epochs
        )
        synth.fit({TABLE: real})
    synth._set_random_state(seed)
    out = synth.sample(len(real))
    return _match_schema(out[TABLE] if isinstance(out, dict) else out, real)


def smote(real: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Leaky reference: every row is interpolated between a real row and one of its
    k nearest real neighbours of the same class (SMOTENC; categorical columns take a
    neighbour's value). Each class is doubled and only the new rows are kept, so the
    table has len(real) rows and the real class balance. Expected: high fidelity and
    utility, high privacy risk."""
    from imblearn.over_sampling import SMOTENC

    X, y = real.drop(columns=C.target), real[C.target]
    counts = y.value_counts()
    if counts.min() < 2:
        raise ValueError("SMOTE needs at least 2 rows of every class")
    sampler = SMOTENC(
        categorical_features=[c for c in C.categorical if c in X.columns],
        sampling_strategy={cls: 2 * n for cls, n in counts.items()},
        k_neighbors=int(min(settings.generation.smote_k_neighbors, counts.min() - 1)),
        random_state=seed,
    )
    X_res, y_res = sampler.fit_resample(X, y)
    new = X_res.iloc[len(X):].assign(**{C.target: y_res.iloc[len(X):].to_numpy()})
    for col in real.columns:
        if pd.api.types.is_integer_dtype(real[col]):
            new[col] = new[col].round()
    # SMOTENC appends the new rows class by class; shuffle so the order carries no label.
    return _match_schema(new, real).sample(frac=1, random_state=seed).reset_index(drop=True)


GENERATORS: dict[str, Generator] = {
    "independent": independent_sample,
    "gaussian_copula": gaussian_copula,
    "ctgan": ctgan,
    "smote": smote,
}


def table_path(generator: str, seed: int, synthetic_dir: Path | None = None) -> Path:
    return (synthetic_dir or settings.paths.synthetic_dir) / generator / f"seed{seed}.csv"


def generate_all(
    real_train: pd.DataFrame,
    generators: list[str],
    seeds: list[int],
    synthetic_dir: Path | None = None,
) -> list[Path]:
    written = []
    for name in generators:
        if name not in GENERATORS:
            print(f"skip {name:16s} unknown generator")
            continue
        for seed in seeds:
            start = time.perf_counter()
            synth = GENERATORS[name](real_train, seed)
            seconds = time.perf_counter() - start
            path = table_path(name, seed, synthetic_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            synth.to_csv(path, index=False)
            consistency = (
                (synth[C.demand] > synth[C.stock]).astype(int) == synth[C.target]
            ).mean()
            print(f"{name:16s} seed {seed}  {len(synth)} rows  stockout rule {consistency:.1%}"
                  f"  {seconds:.1f}s")
            written.append(path)
    return written


def main() -> None:
    from src.prepare import load_split

    parser = argparse.ArgumentParser(description="Generate synthetic tables.")
    parser.add_argument("--generators", nargs="+", default=settings.generation.generators)
    parser.add_argument("--seeds", nargs="+", type=int, default=settings.generation.seeds)
    args = parser.parse_args()
    generate_all(load_split("real_train"), args.generators, args.seeds)


if __name__ == "__main__":
    main()
