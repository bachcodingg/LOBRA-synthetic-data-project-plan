"""Clean, flatten and split the raw table.

Owner: Gia. Schedule: Thu 3 Dec pm.

Input:  config.paths.raw_data (18 columns)
Output: <processed_dir>/real_train.csv (70%), real_holdout.csv (30%), real_small.csv
        (random 10% of real_train), each with config.columns.generation_columns.

The split is done once, stratified on Target with config.split.seed, before any
generator or model sees the data. Only real_train is ever given to a generator.

    python -m src.prepare                    # real data
    LOBRA_FIXTURE=1 python -m src.prepare    # fake fixture
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from config import settings

C = settings.columns
SPLIT_FILES = ("real_train", "real_holdout", "real_small")


@dataclass(frozen=True)
class Splits:
    real_train: pd.DataFrame
    real_holdout: pd.DataFrame
    real_small: pd.DataFrame


def required_raw_columns() -> list[str]:
    """Columns clean() needs. Dropped columns are not required, so placeholder names
    for Route/Shelf in config can't break preparation."""
    return [C.timestamp] + C.categorical + C.numeric + [C.target]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop identifier, personal and no-signal columns, derive hour, fix dtypes."""
    missing = [c for c in required_raw_columns() if c not in raw.columns]
    if missing:
        raise KeyError(f"raw data lacks required columns: {missing}")

    df = raw.copy()
    df["hour"] = pd.to_datetime(df[C.timestamp]).dt.hour.astype("int64")
    df = df[C.generation_columns]
    for col in C.categorical:
        df[col] = df[col].astype(str)
    df[C.target] = df[C.target].astype("int64")
    return df


def split(df: pd.DataFrame, seed: int | None = None) -> Splits:
    """Stratified 70/30 train/holdout split, plus a random 10% of train as real_small.
    Row indices are kept so tests can prove the parts don't overlap."""
    s = settings.split
    seed = s.seed if seed is None else seed
    train, holdout = train_test_split(
        df, test_size=s.holdout_frac, stratify=df[s.stratify_on], random_state=seed
    )
    small = train.sample(frac=s.small_frac, random_state=seed)
    return Splits(real_train=train, real_holdout=holdout, real_small=small)


def save(splits: Splits, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in SPLIT_FILES:
        path = out_dir / f"{name}.csv"
        getattr(splits, name).to_csv(path, index=False)
        paths.append(path)
    return paths


def load_split(name: str, processed_dir: Path | None = None) -> pd.DataFrame:
    """Read one prepared table back with the dtypes clean() produced."""
    path = (processed_dir or settings.paths.processed_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `make prepare` first.")
    return pd.read_csv(path, dtype={c: str for c in C.categorical})


def main() -> None:
    raw_path = settings.paths.raw_data
    if not raw_path.exists():
        raise FileNotFoundError(
            f"{raw_path} not found. Copy the dataset from Teams to data/raw/, set "
            "LOBRA_RAW_DATA, or run on the fake fixture with LOBRA_FIXTURE=1."
        )
    splits = split(clean(pd.read_csv(raw_path)))
    for path in save(splits, settings.paths.processed_dir):
        df = pd.read_csv(path)
        print(f"{path.name:18s} {len(df):5d} rows  positives {df[C.target].mean():.1%}")


if __name__ == "__main__":
    main()
