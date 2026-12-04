"""Generate the 50-row FAKE Warehouse IoT fixture used by CI and the demo site.

Nothing here is drawn from the real data. Values only copy the shape described in
the 2 Dec audit: 18 columns, records every 10 minutes from 1 Jan 2024, warehouses
W1 to W3, roughly uniform independent columns, Target = 1 exactly when
Actual_Demand > Current_Stock_Level, and a few rows with stock above capacity.

    python scripts/make_fixture.py            # writes tests/fixtures/warehouse_fake.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import settings  # noqa: E402

N_ROWS = 50
SEED = 7


def make_fixture(n: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    stock = rng.integers(20, 500, n)
    # Capacity is independent of stock (real |r| <= 0.03) and almost always above it;
    # mirror the real file's ~3.6% of rows with stock above capacity (2 of 50).
    capacity = rng.integers(500, 1000, n)
    over = rng.choice(n, size=2, replace=False)
    capacity[over] = stock[over] - rng.integers(5, 40, 2)

    demand = rng.integers(0, 420, n)

    df = pd.DataFrame(
        {
            "Timestamp": pd.date_range("2024-01-01", periods=n, freq="10min").strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "RFID_Tag_ID": [f"RFID{x:06d}" for x in rng.choice(999_999, n, replace=False)],
            "Order_ID": [f"ORD{x:05d}" for x in rng.choice(99_999, n, replace=False)],
            "Agent_ID": [f"AG{x:03d}" for x in rng.integers(1, 100, n)],
            "Picking_Route_ID": [f"R{x:02d}" for x in rng.integers(1, 50, n)],
            "Shelf_ID": [f"SH{x:02d}" for x in rng.integers(1, 31, n)],
            "Warehouse_ID": rng.choice(["W1", "W2", "W3"], n),
            "Section_ID": [f"S{x:02d}" for x in rng.integers(1, 21, n)],
            "Product_ID": [f"P{x:03d}" for x in rng.integers(1, 101, n)],
            "Current_Stock_Level": stock,
            "Stock_Capacity": capacity,
            "Temperature_C": rng.uniform(18, 28, n).round(1),
            "Humidity_%": rng.uniform(35, 70, n).round(1),
            "Order_Quantity": rng.integers(1, 50, n),
            "Order_Fulfillment_Time_sec": rng.integers(60, 3600, n),
            "Transport_Delay_sec": rng.integers(0, 7200, n),
            "Actual_Demand": demand,
        }
    )
    df["Target"] = (df["Actual_Demand"] > df["Current_Stock_Level"]).astype(int)
    return df[settings.columns.raw_columns]


if __name__ == "__main__":
    out = settings.paths.fixture
    out.parent.mkdir(parents=True, exist_ok=True)
    df = make_fixture()
    df.to_csv(out, index=False, lineterminator="\n")
    print(f"wrote {len(df)} fake rows to {out} (positives: {df['Target'].mean():.0%})")
