"""Privacy M1: exact copies and DCR (leakage control #2: encoders fitted on real_train only)."""

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.privacy import DistanceToTrain, dcr_encoder, evaluate, exact_copies
from src.prepare import clean, split
from src.report import evaluate_rules, evidence_from_results

C = settings.columns


@pytest.fixture(scope="module")
def splits():
    return split(clean(pd.read_csv(settings.paths.fixture)))


def _far_rows(train: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rows that cannot match any training row (stock far outside its range)."""
    rows = train.head(n).copy()
    rows[C.stock] = rows[C.stock] + 10_000
    return rows


def test_exact_copies_counts_real_rows_inside_a_synthetic_table(splits):
    train = splits.real_train
    synth = pd.concat([_far_rows(train, 10), train.iloc[[0, 1, 2]]], ignore_index=True)
    assert exact_copies(synth, train) == 3


def test_exact_copies_counts_a_row_copied_twice_twice(splits):
    train = splits.real_train
    synth = pd.concat([train.iloc[[4, 4]], _far_rows(train, 5)], ignore_index=True)
    assert exact_copies(synth, train) == 2


def test_a_row_differing_in_one_column_is_not_a_copy(splits):
    train = splits.real_train
    assert exact_copies(_far_rows(train, 10), train) == 0


def test_real_train_has_zero_distance_to_itself(splits):
    train = splits.real_train
    assert np.allclose(DistanceToTrain(train)(train), 0)


def test_copied_rows_have_zero_distance_and_far_rows_positive(splits):
    train = splits.real_train
    distance = DistanceToTrain(train)
    assert np.allclose(distance(train.iloc[[0, 1]]), 0)
    assert (distance(_far_rows(train, 3)) > 1).all()


def test_encoder_is_fitted_on_real_train_only(splits):
    train, holdout = splits.real_train, splits.real_holdout
    encoder = dcr_encoder(train)
    scaler = encoder.named_transformers_["numeric"]
    assert np.allclose(scaler.mean_, train[list(scaler.feature_names_in_)].mean())
    onehot = encoder.named_transformers_["categorical"]
    for col, cats in zip(onehot.feature_names_in_, onehot.categories_):
        assert set(cats) == set(train[col])
    # A category never seen in training is encoded, not an error.
    odd = holdout.head(2).copy()
    odd[C.categorical[0]] = "W_unseen"
    assert np.isfinite(DistanceToTrain(train)(odd)).all()


def test_evaluate_writes_holdout_reference_and_one_row_per_table(splits, tmp_path):
    train, holdout = splits.real_train, splits.real_holdout
    paths = []
    for name, table in [("copier", train), ("far", _far_rows(train, len(train)))]:
        path = tmp_path / name / "seed0.csv"
        path.parent.mkdir()
        table.to_csv(path, index=False)
        paths.append((name, 0, path))
    out = evaluate(train, holdout, paths).set_index("generator")
    assert list(out.index) == ["real_holdout", "copier", "far"]
    assert out.loc["copier", "exact_copies"] == len(train.drop_duplicates())
    assert out.loc["copier", "dcr_p5_synthetic"] == pytest.approx(0)
    assert out.loc["far", "dcr_p5_synthetic"] > out.loc["far", "dcr_p5_holdout"]
    assert out["dcr_p5_holdout"].nunique() == 1


def test_privacy_results_reach_the_decision_rules():
    privacy = pd.DataFrame({
        "generator": ["real_holdout", "g", "g", "leaky", "leaky"],
        "seed": [-1, 0, 1, 0, 1],
        "exact_copies": [0, 0, 0, 0, 2],
        "dcr_p5_synthetic": [1.0, 1.4, 1.2, 0.2, 0.3],
        "dcr_p5_holdout": [1.0] * 5,
    })
    good = evaluate_rules(evidence_from_results("g", privacy=privacy))
    assert good["privacy_copies"] is True and good["privacy_distance"] is True
    leaky = evaluate_rules(evidence_from_results("leaky", privacy=privacy))
    assert leaky["privacy_copies"] is False and leaky["privacy_distance"] is False
    # Anonymeter columns are not there yet, so the attack rules stay pending.
    assert good["privacy_singling_out"] is None
