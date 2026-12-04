"""Central settings for the LOBRA synthetic data pipeline.

Everything that the Technical Plan v2 fixes in advance lives here: paths, seeds,
the data split, column roles and the decision thresholds (with their sensitivity
ranges). `report.py` reads the thresholds to print the chapter 8 verdict, so the
rules are written down once and never re-decided after seeing results.

Usage:
    from config import settings
    settings.columns.generation_columns
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parent


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value) if value else default


FIXTURE = ROOT / "tests" / "fixtures" / "warehouse_fake.csv"

# LOBRA_FIXTURE=1 runs the whole pipeline on the 50-row fake fixture (CI, demo site)
# and keeps its outputs apart from real-data outputs.
FIXTURE_MODE = os.environ.get("LOBRA_FIXTURE", "").lower() in {"1", "true", "yes"}
_DATA = ROOT / "data" / "fixture" if FIXTURE_MODE else ROOT / "data"
_RESULTS = ROOT / "results" / "fixture" if FIXTURE_MODE else ROOT / "results"


class Paths(BaseModel):
    # Real data is copied here from the Teams folder; override with LOBRA_RAW_DATA.
    raw_data: Path = Field(
        default_factory=lambda: FIXTURE
        if FIXTURE_MODE
        else _env_path("LOBRA_RAW_DATA", ROOT / "data" / "raw" / "warehouse_iot_dataset.csv")
    )
    fixture: Path = FIXTURE
    processed_dir: Path = _DATA / "processed"
    synthetic_dir: Path = _DATA / "synthetic"
    results_dir: Path = _RESULTS
    site_dir: Path = ROOT / "site"


class Split(BaseModel):
    """Done once, before anything else (plan: Experimental design)."""

    seed: int = 42
    holdout_frac: float = 0.30
    small_frac: float = 0.10  # real_small = 10% of real_train
    stratify_on: str = "Target"


class Columns(BaseModel):
    """Column roles from the 2 Dec dataset audit.

    NOTE: the Route and Shelf column names are placeholders until checked against
    the raw file header (the audit names them only as "Route" and "Shelf").
    """

    target: str = "Target"
    timestamp: str = "Timestamp"
    demand: str = "Actual_Demand"
    stock: str = "Current_Stock_Level"
    capacity: str = "Stock_Capacity"
    temperature: str = "Temperature_C"
    humidity: str = "Humidity_%"

    # Dropped before generation
    identifiers: list[str] = ["RFID_Tag_ID", "Order_ID", "Timestamp"]
    personal: list[str] = ["Agent_ID"]  # GDPR-style quasi-identifier (Ch 6)
    no_signal: list[str] = ["Picking_Route_ID", "Shelf_ID"]

    # Kept for generation
    categorical: list[str] = ["Warehouse_ID", "Section_ID", "Product_ID"]
    derived: list[str] = ["hour"]  # from Timestamp
    numeric: list[str] = [
        "Current_Stock_Level",
        "Stock_Capacity",
        "Temperature_C",
        "Humidity_%",
        "Order_Quantity",
        "Order_Fulfillment_Time_sec",
        "Transport_Delay_sec",
        "Actual_Demand",
    ]

    @property
    def dropped(self) -> list[str]:
        return self.identifiers + self.personal + self.no_signal

    @property
    def raw_columns(self) -> list[str]:
        """The 18 columns of the raw Warehouse IoT table."""
        return (
            self.identifiers
            + self.personal
            + self.no_signal
            + self.categorical
            + self.numeric
            + [self.target]
        )

    @property
    def generation_columns(self) -> list[str]:
        """The 13-column table every generator sees (plan order)."""
        return self.categorical + self.derived + self.numeric + [self.target]

    @property
    def model_features(self) -> list[str]:
        """Raw columns only: no demand-minus-stock feature, which would hand the
        stockout rule to the model and hide whether the generator kept it."""
        return [c for c in self.generation_columns if c != self.target]


class Generation(BaseModel):
    seeds: list[int] = [0, 1, 2, 3, 4]
    generators: list[str] = ["independent", "gaussian_copula", "ctgan", "smote"]
    ctgan_epochs: int = 300  # raise only if quality improves on seed 0
    # The 50-row fixture only proves the code path; 300 epochs there costs ~35 s/seed.
    ctgan_epochs_fixture: int = 10
    smote_k_neighbors: int = 5  # capped at (smallest class size - 1)

    @property
    def effective_ctgan_epochs(self) -> int:
        return self.ctgan_epochs_fixture if FIXTURE_MODE else self.ctgan_epochs


class Threshold(BaseModel):
    """A decision rule value plus the range it is re-run across in Ch 5."""

    value: float
    sensitivity: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _value_inside_range(self) -> "Threshold":
        if self.sensitivity is not None:
            lo, hi = self.sensitivity
            if not lo <= self.value <= hi:
                raise ValueError(f"{self.value} outside sensitivity range {self.sensitivity}")
        return self


class Thresholds(BaseModel):
    """Decision criteria, to be frozen at the Thu 3 Dec meeting."""

    quality_score: Threshold = Threshold(value=0.80, sensitivity=(0.70, 0.90))
    stockout_rule_consistency: Threshold = Threshold(value=0.95, sensitivity=(0.90, 0.99))
    tstr_trtr_ratio: Threshold = Threshold(value=0.90, sensitivity=(0.80, 0.95))
    max_exact_copies: int = 0
    dcr_percentile: float = 5.0  # synth->train p5 must not be below holdout->train p5
    anonymeter_max_risk: Threshold = Threshold(value=0.10, sensitivity=(0.05, 0.20))


class Domain(BaseModel):
    """Business-rule reference values measured on the real data (2 Dec audit)."""

    temperature_range: tuple[float, float] = (18.0, 28.0)
    humidity_range: tuple[float, float] = (35.0, 70.0)
    real_capacity_violation_rate: float = 0.036  # stock > capacity in real data
    real_positive_rate: float = 0.319


class Privacy(BaseModel):
    # Confirmed with Hannu via Mahedi on Thu 3 Dec; these are the plan's candidates.
    protected_columns: list[str] = ["Current_Stock_Level", "Actual_Demand", "Target"]
    linkability_aux_columns: list[str] = ["Warehouse_ID", "Product_ID", "Order_Quantity"]
    n_attacks: int = 500  # capped at the control (real_holdout) size
    singling_out_mode: Literal["univariate", "multivariate"] = "multivariate"
    singling_out_n_cols: int = 3  # columns per multivariate singling-out query
    singling_out_max_attempts: int = 200_000  # stops the query search on tiny tables
    linkability_n_neighbors: int = 1


class Statistics(BaseModel):
    bootstrap_resamples: int = 1000
    ci_level: float = 0.95
    bootstrap_seed: int = 42


class Site(BaseModel):
    # Binned histograms of REAL columns appear on the demo page only once Hannu approves.
    show_real_histograms: bool = False


class Decision(BaseModel):
    """How the verdict handles the three cases the plan's outcomes did not cover
    (docs/research_design.md, "Gaps"). True = the proposed answers: a fidelity-only
    failure gives "share under agreement"; two or more failed attacks, or one above the
    attack sensitivity range, give "do not share". Inference always uses the worst
    protected column. False = such cases stay "unresolved" for the team to decide."""

    close_gaps: bool = True


class Settings(BaseModel):
    # "proposed" until the Thu 3 Dec meeting confirms docs/research_design.md;
    # then set to "frozen" and tag the commit `design-frozen`.
    design_status: Literal["proposed", "frozen"] = "proposed"
    paths: Paths = Paths()
    split: Split = Split()
    columns: Columns = Columns()
    generation: Generation = Generation()
    thresholds: Thresholds = Thresholds()
    domain: Domain = Domain()
    privacy: Privacy = Privacy()
    statistics: Statistics = Statistics()
    site: Site = Site()
    decision: Decision = Decision()


settings = Settings()
