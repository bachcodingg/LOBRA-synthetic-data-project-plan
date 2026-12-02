"""Clean, flatten and split the raw table.

Input:  config.paths.raw_data (18 columns)
Output: data/processed/real_train.csv (70%), real_holdout.csv (30%), real_small.csv
        (random 10% of real_train), each with config.columns.generation_columns.

Steps: drop identifiers/personal/no-signal columns, derive hour from Timestamp,
stratified split on Target with config.split.seed (done once, before anything else).

Owner: Gia. Schedule: Thu 3 Dec pm.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("src/prepare.py is scheduled for Thu 3 Dec pm (owner: Gia).")


if __name__ == "__main__":
    main()
